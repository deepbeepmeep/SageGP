# Copyright 2026 DeepBeepMeep, Apache-2.0.
"""Offline compiled SM100/103 INT8 QK and native E4M3 PV attention."""
import json
import struct
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _kernel(device, dim, dtype):
    major, minor = torch.cuda.get_device_capability(device)
    name = f"fp8_{dim}_{'fp16' if dtype == torch.float16 else 'bf16'}_sm{major}{minor}a"
    root = Path(__file__).parent / "cubins"
    shared = json.loads((root / "shared.json").read_text())[name]
    with torch.cuda.device(device):
        image = (root / (name + ".cubin")).read_bytes()
        kernel = torch.cuda._utils._cuda_load_module(image, ["sagegp_fp8"])["sagegp_fp8"]
        if shared >= 48 * 1024:
            kernel.set_shared_memory_config(shared)
    return kernel, shared


def forward(q, k, v, out, qs, ks, vs, layout, causal, gran, scale, return_lse, *,
            lengths=None, repeated=False, logical_keys=None):
    """Same packed ABI as Sage2++. A compact bank supplies its two expanded tiles."""
    if layout:
        q, k, v, out = (x.transpose(1, 2) for x in (q, k, v, out))
    b, rows, heads, dim = q.shape
    stored, kv = k.shape[1:3]
    keys = stored if logical_keys is None else logical_keys
    if not (gran == 2 and dim in (64, 128) and min(b, rows, heads, kv, stored) > 0 and heads % kv == 0
            and q.dtype == k.dtype == torch.int8 and v.dtype == torch.float8_e4m3fn
            and out.dtype in (torch.float16, torch.bfloat16) and out.shape == q.shape
            and k.shape == (b, stored, kv, dim) and v.shape == (b, dim, kv, (stored+63)//64*64)
            and qs.shape == (b, heads, (rows+127)//128*4) and ks.shape == (b, kv, (keys+63)//64)
            and vs.shape == (b, kv, dim)
            and all(x.device == q.device and x.is_contiguous() and x.dtype == torch.float32 for x in (qs, ks, vs))
            and all(x.device == q.device and x.stride(-1) == 1 and x.data_ptr() % 16 == 0
                    and all(s % 16 == 0 for s in x.stride()[:3])
                    and sum((i-1)*s for i, s in zip(x.shape, x.stride())) < 2**31 for x in (q, k, v, out))):
        raise ValueError("Unsupported SM100/103 FP8 bank")
    mode = 3 if causal else 0
    if lengths is not None:
        from ..padding import validate_fp8_tail
        validate_fp8_tail(lengths, "repeated" if repeated else "masked", b, q.device, keys)
        mode = 2 if repeated else (4 if lengths.dtype == torch.bool else 1)
    if keys != stored and not (repeated and lengths is not None and stored == 128 and keys > stored and keys % 64 == 0):
        raise ValueError("Invalid compact FP8 bank")
    kernel, shared = _kernel(q.device, dim, out.dtype)
    lse = qs.new_empty((b, heads, rows)) if return_lse else None
    scale_bits = struct.unpack('<i', struct.pack('<f', scale))[0]
    # Triton's last two ABI parameters are unused global and profiling scratch pointers.
    kernel(((rows+127)//128, heads, b), (256, 1, 1),
           [q, k, v, out, qs, ks, vs, q if lengths is None else lengths, q if lse is None else lse,
            rows, keys, heads, kv, stored, mode, int(return_lse), scale_bits,
            *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3], q, q],
           shared_mem=shared, stream=torch.cuda.current_stream(q.device))
    torch.autograd.graph.increment_version(out)
    return lse
