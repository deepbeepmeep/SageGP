# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Calibrated Sage2 attention. The ranked kernel uses INT8 and FP16 from Ampere onwards."""

from functools import lru_cache
from pathlib import Path
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from .common import optional_image
from . import wide
from ..calibration import pack_qk
from ..routes import winner


def balanced(query, key, v, *, recycle_q=False):
    """Sample per-channel magnitudes and center K. Rescale Q and K reciprocally."""
    from .values import pack_value

    _, n, h, _ = key.shape
    t = query.size(1)
    pitch = triton.cdiv(n, 64) * 64
    if (
        v.shape != (1, n, h, 128)
        or key.shape != v.shape
        or query.shape != (1, t, h, 128)
        or not 1 <= h <= 65535
        or min(t, n) < 128
        or max(t * 2, pitch) * h * 128 >= 2**31
        or torch.is_grad_enabled()
        or any(
            x.device != v.device or not x.is_contiguous() or x.dtype != torch.bfloat16 or x.data_ptr() % 16
            for x in (query, key, v)
        )
    ):
        raise ValueError("Invalid input to balanced attention")
    image = optional_image(v.device, "centered")
    if image is None:
        raise RuntimeError("Missing calibrated Sage2 kernel")
    with torch.cuda.device(v.device):
        out = query if recycle_q else torch.empty_like(query)
        (q, qs), (k, ks) = pack_qk(query, key, "per_warp", out=out)
        codes, scale, _ = pack_value(v, True)
        blocks = triton.cdiv(t, 128)
        limit = max(1, (torch.cuda.get_device_properties(v.device).multi_processor_count << 32) // (128 * n * h))
        for first in range(0, blocks, limit):
            image.centered(
                (min(limit, blocks - first), h, 1),
                (32, 4, 1),
                [q, k, codes, out, qs, ks, scale, t, n, h, pitch, first],
                shared_mem=32768,
                stream=torch.cuda.current_stream(),
            )
        torch.autograd.graph.increment_version(out)
    return out


@triton.jit
def _balanced_bounds(Ratio, PARTS, BOUNDS, VS, H, GROUPS, BLOCK: tl.constexpr):
    head = tl.program_id(1)
    row = tl.arange(0, BLOCK)
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    src = PARTS + (head * GROUPS + row[:, None]) * 256 + col[None, :]
    stride = H * GROUPS * 256
    q = tl.max(tl.load(src, row[:, None] < GROUPS, 0.0), 0)
    k = tl.max(tl.load(src + stride, row[:, None] < GROUPS, 0.0), 0)
    v = tl.max(tl.load(src + 2 * stride, row[:, None] < GROUPS, 0.0), 0)
    ratio = tl.sqrt(tl.maximum(1.0e-12, k) / tl.maximum(1.0e-12, q))
    # The compact head has already discarded low-contribution coordinates.
    # A gentle eighth-root balance limits errors on the remaining outliers.
    ratio = tl.sqrt(tl.sqrt(ratio))
    tl.store(Ratio + head * 256 + col, tl.maximum(0.0001, tl.minimum(10000.0, ratio)))
    tl.store(BOUNDS + head * 256 + col, (q * 0.0625) * k)
    # A 64-key FP16 partial cannot overflow at this scale. Preserve exponent range
    # for small BF16 values too. exp2(-126) is the smallest normal FP32 scale.
    exponent = tl.maximum(-126.0, tl.ceil(tl.log2(tl.maximum(v, 1.0e-37))) - 9.0)
    tl.store(VS + head * 256 + col, tl.exp2(exponent))


@triton.jit
def _rank(X, V, Order, Center, Ratio, Flags, O, S, VO, VS, N, H, ROWS: tl.constexpr, PAD, KEY: tl.constexpr):
    tile, h = tl.program_id(0), tl.program_id(1)
    i = tile * ROWS + tl.arange(0, ROWS)
    row = (i * H + h) * 256
    c = tl.arange(0, 256)
    if KEY:
        dst = O + (h * N + i[:, None]) * 256
    else:
        dst = O + row[:, None] * 2
        v = tl.load(V + row[:, None] + c[None, :], i[:, None] < N, 0.0).to(tl.float32)
        v /= tl.load(VS + h * 256 + c)[None, :]
        tl.store(VO + (h * N + i[:, None]) * 256 + c[None, :], v, i[:, None] < N)
    if tl.load(Flags + h):
        d = tl.arange(0, 128)
        col = tl.load(Order + h * 256 + d).to(tl.int32)
        x = tl.load(X + row[:, None] + col[None, :], i[:, None] < N, 0.0).to(tl.float32)
        if KEY:
            x = tl.where(i[:, None] < N, x - tl.load(Center + h * 256 + col)[None, :], 0.0)
        adjust = tl.load(Ratio + h * 256 + col)[None, :]
        x = x / adjust if KEY else x * adjust
        scale = tl.maximum(tl.max(tl.max(tl.abs(x), 1), 0) / 127.0, 2.0**-126)
        tl.store(dst + d[None, :], libdevice.rint(x / scale).to(tl.int8), i[:, None] < N)
    else:
        full = tl.load(X + row[:, None] + c[None, :], i[:, None] < N, 0.0).to(tl.float32)
        if KEY:
            full = tl.where(i[:, None] < N, full - tl.load(Center + h * 256 + c)[None, :], 0.0)
        scale = tl.maximum(tl.max(tl.max(tl.abs(full), 1), 0) / 127.0, 2.0**-126)
        tl.store(dst + c[None, :], libdevice.rint(full / scale).to(tl.int8), i[:, None] < N)
    tl.store(S + h * PAD + tile, scale)


@lru_cache(None)
def _ranked_kernel(device, portable=False):
    if not hasattr(torch.cuda._utils, "_cuda_load_module"):
        return None
    if portable or torch.cuda.get_device_capability(device)[0] in (8, 9):
        path = Path(__file__).parents[1] / "sm89/cubins/ranked.fatbin"
        if not path.is_file():
            return None
        with torch.cuda.device(device):
            image = torch.cuda._utils._cuda_load_module(path.read_bytes(), ["ranked", "complete"])
            op, full = image["ranked"], image["complete"]
    else:
        image = optional_image(device, "wide/ranked")
        if image is None:
            return None
        op, full = image.ranked, image.complete
    op.set_shared_memory_config(49152)
    full.set_shared_memory_config(65536)
    return op, full


def ranked_geometry(device, dtype, batch, queries, keys, heads, kv_heads, dim):
    return (
        device.type == "cuda"
        and queries * heads * dim < 2**30
        and wide.eligible(batch, queries, keys, heads, kv_heads, dim, dtype)
        and (
            _has_owned(device)
            if torch.cuda.get_device_capability(device)[0] == 12
            else _ranked_kernel(device) is not None
        )
    )


@lru_cache(None)
def _has_owned(device):
    return wide.cubin(device, "wide/owned").is_file()


def direct_kernel(q, k, v):
    """Eligible unmasked NHD inputs to Fast attention with the default softmax scale."""
    if (
        q.ndim != 4
        or k.ndim != 4
        or q.size(0) != 1
        or k.size(0) != 1
        or v.shape != k.shape
        or q.size(3) != k.size(3)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not q.is_cuda
        or any(
            x.dtype != torch.bfloat16 or x.device != q.device or not x.is_contiguous() or x.data_ptr() % 16
            for x in (q, k, v)
        )
    ):
        return None
    t, n, h, kv, dim = q.size(1), k.size(1), q.size(2), k.size(2), q.size(3)
    if dim == 256 and ranked_geometry(q.device, q.dtype, 1, t, n, h, kv, dim):
        # On Blackwell retain all 144 mixed score channels and their exact rounding.
        # The portable kernel uses INT8 and FP16 exclusively.
        if torch.cuda.get_device_capability(q.device)[0] == 12:
            return "wide_owned"
        return "ranked"
    if t != n and winner(q.device, "balanced", t, n, h, kv, dim) and optional_image(q.device, "centered") is not None:
        return "balanced"
    return None


def ranked(q, k, v, *, recycle_q=False, decisions=None, portable=False):
    """Bounded rank-128 or full 256-channel INT8 per head, with FP16 values."""
    _, n, h, _ = q.shape
    if (
        not wide.eligible(1, n, n, h, h, 256, q.dtype)
        or torch.is_grad_enabled()
        or any(
            x.device != q.device
            or x.shape != (1, n, h, 256)
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.data_ptr() % 16
            for x in (q, k, v)
        )
    ):
        raise ValueError("Invalid wide input")
    kernels = _ranked_kernel(q.device, portable)
    if kernels is None or q.numel() >= 2**30:
        raise ValueError("Unsupported ranked input or missing device image")
    compact, full = kernels
    with torch.cuda.device(q.device):
        groups = triton.cdiv(n, 64)
        center, ratio, bounds, vs = torch.empty((4, h, 256), dtype=torch.float32, device=q.device).unbind()
        parts = torch.empty((3, h, groups, 256), dtype=torch.float32, device=q.device)
        flags = torch.empty((h,), dtype=torch.uint8, device=q.device)
        order = flags.new_empty((h, 256))
        wide._center[(h,)](k, center, n, *k.stride()[1:3])
        wide._ranges[(groups * 4, h)](
            q, k, v, center, parts, n, h, *q.stride()[1:3], *k.stride()[1:3], *v.stride()[1:3], groups
        )
        _balanced_bounds[(8, h)](ratio, parts, bounds, vs, h, groups, triton.next_power_of_2(groups))
        wide._select[(h,)](bounds, order, flags, 128)
        if decisions is not None:
            decisions.copy_(flags)
        del parts
        values = q.new_empty((h, n, 256), dtype=torch.float16)

        key = q.new_empty((h, n, 256), dtype=torch.int8)
        out = q if recycle_q else torch.empty_like(q)
        ks, qs = vs.new_empty((h, groups)), vs.new_empty((h, groups * 4))
        for x, data, scales, rows, is_key in ((k, key, ks, 64, True), (q, out.view(torch.int8), qs, 16, False)):
            _rank[(triton.cdiv(n, rows), h)](
                x, v, order, center, ratio, flags, data, scales, values, vs, n, h, rows, scales.size(1), is_key
            )
        args = [key, values, out, qs, ks, vs, flags, n, h]
        stream = torch.cuda.current_stream()
        compact((groups, h, 1), (32, 4, 1), args, shared_mem=49152, stream=stream)
        full((groups, h, 1), (32, 4, 1), args, shared_mem=65536, stream=stream)
        torch.autograd.graph.increment_version(out)
    return out
