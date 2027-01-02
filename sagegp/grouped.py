# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Staged Sage2 GQA. Share the rounded sink correction across Ampere, Ada, Hopper and Blackwell."""

import torch

from functools import lru_cache
from pathlib import Path
from .sm120.common import optional_image
from .routes import winner


@lru_cache(None)
def _portable(device, name):
    if not hasattr(torch.cuda._utils, "_cuda_load_module"):
        return None
    path = Path(__file__).parent / "sm89/cubins" / (name + ".fatbin")
    if not path.is_file():
        return None
    with torch.cuda.device(device):
        names = ["scale_sinks"] if name == "sink" else ["grouped_plain", "grouped_lse"]
        return torch.cuda._utils._cuda_load_module(path.read_bytes(), names)


def _image(device, per_thread):
    if per_thread:
        return _portable(device, "precise_thread")
    return optional_image(device, "precise_grouped")


def _sink(device, portable):
    if portable:
        mod = _portable(device, "sink")
        return mod["scale_sinks"] if mod is not None else None
    mod = optional_image(device, "sage3/sink")
    return mod.scale_sinks if mod is not None else None


def _check(x, device, dtype, shape):
    if (
        x.shape != shape
        or x.device != device
        or x.dtype != dtype
        or not x.is_contiguous()
        or x.data_ptr() % x.element_size()
    ):
        raise ValueError(f"Expected contiguous {dtype} {shape} on {device}")


def available(device, per_thread=False):
    return _image(device, per_thread) is not None and _sink(device, per_thread) is not None


def scale_sinks_(out, lse, correction, sink_lse, *, portable=False):
    """Use a base-2 LSE and correction, natural-log sink masses and rounded BF16 output."""
    device = out.device
    _, rows, heads, _ = out.shape
    _check(out, device, torch.bfloat16, (1, rows, heads, 128))
    if not rows or not 1 <= heads <= 65535 or heads * rows >= 2**31 or out.data_ptr() % 16 or torch.is_grad_enabled():
        raise ValueError("Expected aligned inference output")
    for x in (lse, correction):
        _check(x, device, torch.float32, (1, heads, rows))
    _check(sink_lse, device, torch.float32, (heads,))
    op = _sink(device, portable)
    if op is None:
        raise RuntimeError("Missing SageGP sink image")
    with torch.cuda.device(device):
        op(
            ((rows + 31) // 32, heads, 1),
            (256, 1, 1),
            [out, lse, correction, sink_lse, rows, heads],
            shared_mem=0,
            stream=torch.cuda.current_stream(),
        )
        torch.autograd.graph.increment_version(out)
    return out


def attention(
    out, q, k, v, qs, ks, vs, *, lengths=None, return_lse=False, correction=None, sink_lse=None, per_thread=False
):
    """Borrow staged NHD tensors. Padding must have been excluded before packing.
    A sliced Q may reuse its BF16 output rows. Raw LSE remains in base two.
    """
    device = out.device
    _, rows, heads, _ = q.shape
    _, keys, kv, _ = k.shape
    if (
        not 0 < kv <= heads <= 65535
        or heads % kv
        or not rows
        or not keys
        or torch.is_grad_enabled()
        or q.shape != (1, rows, heads, 128)
        or q.dtype != torch.int8
        or q.device != device
        or q.stride(3) != 1
        or q.stride(1) < q.stride(2) * (heads - 1) + 128
        or q.stride(2) < 128
        or q.stride(2) % 16
        or q.stride(1) % 16
        or max(rows * q.stride(1), keys * kv * 128, rows * heads * 128) >= 2**31
    ):
        raise ValueError("Invalid grouped NHD inference layout")
    _check(out, device, torch.bfloat16, (1, rows, heads, 128))
    _check(k, device, torch.int8, (1, keys, kv, 128))
    _check(v, device, torch.float8_e4m3fn, (1, 128, kv, (keys + 63) // 64 * 64))
    qgroups, kgroups = (32, 4) if per_thread else (4, 1)
    for x, shape in (
        (qs, (1, heads, (rows + 127) // 128 * qgroups)),
        (ks, (1, kv, (keys + 63) // 64 * kgroups)),
        (vs, (1, kv, 128)),
    ):
        _check(x, device, torch.float32, shape)
    if any(x.data_ptr() % 16 for x in (q, k, v, out)):
        raise ValueError("Expected 16-byte aligned attention data")
    if (correction is None) != (sink_lse is None):
        raise ValueError("Provide both a centering correction and sink masses")
    if sink_lse is not None:
        _check(correction, device, torch.float32, (1, heads, rows))
        _check(sink_lse, device, torch.float32, (heads,))
    if lengths is not None:
        _check(lengths, device, torch.int32, (1,))
    else:
        lengths = torch.full((1,), keys, device=device, dtype=torch.int32)
    image = _image(device, per_thread)
    if image is None or (sink_lse is not None and not available(device, per_thread)):
        raise RuntimeError("Missing SageGP grouped image")
    with torch.cuda.device(device):
        needs_lse = return_lse or sink_lse is not None
        lse = torch.empty((1, heads, rows), device=device, dtype=torch.float32) if needs_lse else qs
        if per_thread:
            kernel = image["grouped_lse" if needs_lse else "grouped_plain"]
        else:
            kernel = image.grouped_lse if needs_lse else image.grouped_plain
        args = [
            q,
            k,
            v,
            out,
            lse,
            qs,
            ks,
            vs,
            lengths,
            rows,
            keys,
            heads,
            kv,
            v.size(3),
            out.stride(1),
            out.stride(2),
            q.stride(1),
            q.stride(2),
        ]
        blocks = (rows + 127) // 128
        limit = max(1, (torch.cuda.get_device_properties(device).multi_processor_count << 32) // (128 * keys * heads))
        for first in range(0, blocks, limit):
            kernel(
                (min(blocks - first, limit), heads, 1),
                (32, 4, 1),
                [*args, first],
                shared_mem=32768,
                stream=torch.cuda.current_stream(),
            )
        torch.autograd.graph.increment_version(out)
        if needs_lse:
            torch.autograd.graph.increment_version(lse)
        if sink_lse is not None:
            scale_sinks_(out, lse, correction, sink_lse, portable=per_thread)
        return (out, lse) if return_lse else out


def staged_sinks(out, packed, settings, correction, sink_lse, *, staged=None):
    """Preserve each staged packing and accumulation type, including FP32 on Hopper."""
    if (
        out.ndim != 4
        or out.shape[0] != 1
        or out.size(3) != 128
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or torch.is_grad_enabled()
        or settings.get("tcgen05")
        or settings.get("softmax_dim", 128) != 128
        or out.data_ptr() % 16
    ):
        return None
    (q, qs), (k, ks), (v, vs, vm) = packed
    rows, h = out.shape[1:3]
    keys, kv = k.shape[1:3]
    if (
        q.shape != out.shape
        or not winner(out.device, "precise", rows, keys, h, kv)
        or max(rows * q.stride(1), keys * kv * 128, rows * h * 128) >= 2**31
        or h > 65535
        or any(
            x is None or x.device != out.device or x.dtype != torch.float32 or not x.is_contiguous()
            for x in (correction, sink_lse)
        )
        or correction.shape != (1, h, rows)
        or sink_lse.shape != (h,)
    ):
        return None
    cc = torch.cuda.get_device_capability(out.device)
    thread = cc == (8, 9) and settings.get("qk_quant_gran") == "per_thread" and settings.get("k_block", 64) == 64
    warp = cc in ((12, 0), (12, 1)) and settings.get("qk_quant_gran") == "per_warp"
    if (
        (thread or warp)
        and not settings.get("smooth_v")
        and vm is None
        and settings.get("pv_accum_dtype") == "fp32+fp16"
        and v.dtype == torch.float8_e4m3fn
        and all(x is not None and x.device == out.device and x.is_contiguous() for x in (k, v, qs, ks, vs))
        and q.stride(-1) == 1
        and q.stride(2) >= 128
        and q.stride(1) >= q.stride(2) * (h - 1) + 128
        and q.stride(2) % 16 == 0
        and q.stride(1) % 16 == 0
        and not any(x.data_ptr() % 16 for x in (q, k, v))
        and available(out.device, thread)
    ):
        packed.clear()
        return attention(out, q, k, v, qs, ks, vs, correction=correction, sink_lse=sink_lse, per_thread=thread)
    if cc[0] in (8, 9) and staged is not None and _sink(out.device, True) is not None:
        result, lse = staged(out, packed, settings, None, return_lse=True)
        return scale_sinks_(result, lse, correction, sink_lse, portable=True)
    return None
