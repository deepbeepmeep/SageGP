# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Common Sage2 calibration for per-block, per-thread and per-warp quantization."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sample(Q, K, Ratio, t, n, h, M: tl.constexpr, Thread: tl.constexpr):
    head = tl.program_id(1)
    d = tl.program_id(0) * 32 + tl.arange(0, 32)
    i = tl.arange(0, M)
    qi = i * (t - 1) // (M - 1)
    ki = i * (n - 1) // (M - 1)
    q = tl.load(Q + (qi[:, None] * h + head) * 128 + d[None, :]).to(tl.float32)
    k = tl.load(K + (ki[:, None] * h + head) * 128 + d[None, :]).to(tl.float32)
    mu = tl.sum(k, 0) * (1.0 / M)
    k = k - mu[None, :]
    # Halfway to equalizing the two per-channel peaks in log space.
    # Limit the influence of a single large sample on the other operand.
    qh = tl.max(tl.abs(q), 0)
    kh = tl.max(tl.abs(k), 0)
    ratio = tl.sqrt(tl.sqrt(tl.maximum(1.0e-12, kh) / tl.maximum(1.0e-12, qh)))
    # Per-thread tiles have much smaller scale groups. Damp the correction
    # once more so that sampling noise cannot dominate these local peaks.
    if Thread:
        ratio = tl.sqrt(ratio)
    tl.store(Ratio + head * 128 + d, tl.maximum(1.0e-4, tl.minimum(1.0e4, ratio)))


@triton.jit
def _sum_keys(K, Sums, n, h):
    # Avoid a full FP32 key temporary. Each reduction reads a coalesced 128 x 64 tile.
    head = tl.program_id(1)
    group = tl.program_id(0) // 2
    d = (tl.program_id(0) % 2) * 64 + tl.arange(0, 64)
    i = group * 128 + tl.arange(0, 128)
    x = tl.load(K + (i[:, None] * h + head) * 128 + d[None, :], i[:, None] < n, 0.0)
    tl.store(Sums + (group * h + head) * 128 + d, tl.sum(x.to(tl.float32), 0))


@triton.jit
def _int8(
    X,
    Center,
    Ratio,
    O,
    S,
    n,
    h,
    groups,
    pitch: tl.constexpr,
    M: tl.constexpr,
    KEY: tl.constexpr,
    LANES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(1)
    tile = tl.program_id(0)
    offset = tl.arange(0, M // LANES)
    if LANES == 8:  # eight residue classes of query rows
        i = (tile // 8) * M + offset * 8 + tile % 8
    elif LANES == 4:  # adjacent key pairs, every eight rows
        i = (tile // 4) * M + (offset // 2) * 8 + 2 * (tile % 4) + offset % 2
    else:
        i = tile * M + offset
    d = tl.arange(0, 128)
    idx = (i[:, None] * h + head) * 128 + d[None, :]
    x = tl.load(X + idx, i[:, None] < n, 0.0).to(tl.float32)
    r = tl.load(Ratio + head * 128 + d)[None, :]
    if KEY:
        u = tl.load(Center + head * 128 + d)
        x = tl.where(i[:, None] < n, (x - u[None, :]) / r, 0.0)
    else:
        x = x * r
    if BLOCK and not KEY:
        x *= 1.44269504 * (128.0**-0.5)
    peak = tl.max(tl.max(tl.abs(x), 1), 0)
    if LANES > 1 or BLOCK:
        unit = peak / 127.0
        if LANES > 1:
            unit += 1.0e-7
        code = x / tl.where(unit > 0.0, unit, 1.0)
        code += tl.where(code >= 0.0, 0.5, -0.5)
    else:
        peak = tl.maximum(peak, 1.0e-7)
        unit = peak / 127.0
        code = libdevice.rint(x * (127.0 / peak))
    tl.store(O + (i[:, None] * h + head) * pitch + d[None, :], code.to(tl.int8), i[:, None] < n)
    tl.store(S + head * groups + tile, unit)


def pack_qk(query, key, granularity, *, q_block=128, k_block=64, out=None):
    """Reciprocal channel balancing in the native Sage2 packing layout."""
    _, n, h, _ = key.shape
    t = query.size(1)
    if (
        granularity not in ("per_warp", "per_thread", "per_block")
        or q_block not in (64, 128)
        or k_block not in (64, 128)
        or key.shape != (1, n, h, 128)
        or query.shape != (1, t, h, 128)
        or not 0 < h <= 65535
        or min(t, n) < 128
        or max(t, n) * h * 128 >= 2**31
        or torch.is_grad_enabled()
        or not query.is_cuda
        or any(x.device != query.device or not x.is_contiguous() or x.dtype != torch.bfloat16 for x in (key, query))
    ):
        raise ValueError("Invalid 128-channel calibration layout")
    if out is not None and (
        out.shape != query.shape
        or out.device != query.device
        or not out.is_contiguous()
        or out.dtype != query.dtype
        or t * h * 256 >= 2**31
        or torch._C._overlaps(out, key)
        or (torch._C._overlaps(out, query) and out.data_ptr() != query.data_ptr())
    ):
        raise ValueError("Invalid output workspace")
    with torch.cuda.device(query.device):
        # Sample only for the multipliers. Include every key in the origin.
        ratio = key.new_empty((h, 128), dtype=torch.float32)
        _sample[(4, h)](query, key, ratio, t, n, h, 128, granularity == "per_thread")
        groups = triton.cdiv(n, 128)
        sums = ratio.new_empty((groups, h, 128))
        _sum_keys[(groups * 2, h)](key, sums, n, h)
        center = sums.sum(0).mul_(1.0 / n)
        del sums

        def pack(x, is_key):
            block = granularity == "per_block"
            lanes = (4 if is_key else 8) if granularity == "per_thread" else 1
            if is_key:
                m, groups = k_block, triton.cdiv(n, k_block) * lanes
            else:
                m = q_block if block else q_block // 4
                groups = triton.cdiv(t, q_block) * (1 if block else 4) * lanes
            buf = torch.empty_like(x, dtype=torch.int8) if is_key or out is None else out.view(torch.int8)[..., :128]
            scales = x.new_empty((1, h, groups), dtype=torch.float32)
            _int8[(triton.cdiv(x.size(1), m) * lanes, h)](
                x, center, ratio, buf, scales, x.size(1), h, groups, buf.stride(2), m, is_key, lanes, block
            )
            if not is_key and out is not None:
                torch.autograd.graph.increment_version(out)
            return buf, scales

        return pack(query, False), pack(key, True)


@triton.jit
def _short_mask(Q, K, V, Mask, Out, heads, rows, keys, mh, mq, mk, M: tl.constexpr, N: tl.constexpr):
    # With one query and one KV tile the exact input mantissas cost
    # less than the FP4 calibration and the extra packed buffers.
    h = tl.program_id(0)
    i = tl.arange(0, M)
    j = tl.arange(0, N)
    d = tl.arange(0, 128)
    qo = (i[:, None] * heads + h) * 128 + d[None, :]
    kv = (j[:, None] * heads + h) * 128 + d[None, :]
    q = tl.load(Q + qo, i[:, None] < rows, 0)
    k = tl.load(K + kv, j[:, None] < keys, 0)
    keep = tl.load(Mask + h * mh + i[:, None] * mq + j[None, :] * mk, (i[:, None] < rows) & (j[None, :] < keys), 0)
    z = tl.dot(q, tl.trans(k)) * 0.12751743082459868
    z = tl.where(keep, z, -float("inf"))
    mx = tl.max(z, 1)
    z = tl.exp2(z - tl.where(mx == -float("inf"), 0.0, mx)[:, None])
    den = tl.sum(z, 1)
    v = tl.load(V + kv, j[:, None] < keys, 0)
    p = z / tl.where(den > 0.0, den, 1.0)[:, None]
    y = tl.dot(p.to(tl.bfloat16), v)
    tl.store(Out + qo, y, i[:, None] < rows)


def short_mask(q, k, v, mask):
    """Single-tile boolean attention in BF16. Avoid lossy short-bank calibration."""
    if (
        not q.is_cuda
        or q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or q.size(0) != 1
        or k.size(0) != 1
        or q.size(3) != 128
        or k.size(3) != 128
        or min(q.size(1), k.size(1), q.size(2)) <= 0
        or torch.is_grad_enabled()
        or any(x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device != q.device for x in (q, k, v))
    ):
        raise ValueError("Expected contiguous BF16 NHD inference inputs")
    n, h, keys = q.size(1), q.size(2), k.size(1)
    if k.size(2) != h or max(n, keys) > 64 or mask.device != q.device or mask.dtype != torch.bool:
        raise ValueError("Expected up to 64 rows per bank, equal heads and a boolean mask")
    strides = mask.expand(1, h, n, keys).stride()[1:]
    out = torch.empty_like(q)
    m, b = (max(16, 1 << (size - 1).bit_length()) for size in (n, keys))
    with torch.cuda.device(q.device):
        _short_mask[(h,)](q, k, v, mask, out, h, n, keys, *strides, m, b, num_warps=4)
    torch.autograd.graph.increment_version(out)
    return out
