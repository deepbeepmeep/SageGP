# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
# Block attention follows SageAttention's attn_qk_int8_per_block.py,
# Copyright (c) 2024 by SageAttention team, Apache-2.0 (see LICENSE).
"""Graph-safe attention over a physical K/V bank with a known right tail.

Device lengths always describe the prefix, in tokens. In masked mode
the tail is excluded. In repeated mode every tail row participates and
the caller guarantees identical K AND V rows after all transformations.
"""
import struct
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl


def supports_fp8(capability, tokens):
    """Device images and packing contracts of this build."""
    if capability == (9, 0):
        from sageattention import core
        return core.SM90_ENABLED and hasattr(torch.ops.sageattention_qattn_sm90, "padded_fp8")
    return capability in ((10, 0), (10, 3)) or (
        capability in ((8, 9), (12, 0), (12, 1)) and tokens % 64 == 0)


def validate(lengths, mode, batch, device):
    if mode not in ("masked", "repeated"):
        raise ValueError("padding_mode must be 'masked' or 'repeated'")
    if not (isinstance(lengths, torch.Tensor) and lengths.device == device and
            lengths.dtype == torch.int32 and lengths.shape == (batch,) and lengths.is_contiguous()):
        raise ValueError("valid_lengths must be a contiguous int32 vector on the input device, one length per batch item")


def validate_fp8_tail(lengths, mode, batch, device, keys):
    """Staged kernels can also consume the right-padded projection mask directly."""
    if mode == "masked" and isinstance(lengths, torch.Tensor) and lengths.dtype == torch.bool:
        if lengths.device != device or lengths.shape != (batch, 1, keys) or not lengths.is_contiguous():
            raise ValueError("Expected a contiguous boolean prefix mask on the input device")
        return
    validate(lengths, mode, batch, device)


@lru_cache(None)
def _kernel(device, dim, dtype, gran, compact):
    prefix = "compact" if compact else "padding"
    name = f"{prefix}_{dim}_{'bf16' if dtype == torch.bfloat16 else 'fp16'}_{gran}"
    with torch.cuda.device(device):
        path = Path(__file__).parent / "sm89/cubins/padding.fatbin"
        return torch.cuda._utils._cuda_load_module(path.read_bytes(), [name])[name]


def store_compact(k, v, codes_k, codes_v):
    """Retain a prefix rounded to 16, both K pad codes and a representative V.
    Pack the full projections first, including centering and scale reductions.
    Callers keep the small original scale arrays and logical sequence length.
    """
    cc = torch.cuda.get_device_capability(k.device) if v.dtype == torch.float8_e4m3fn else None
    mixed = 4 if cc in ((8, 9), (9, 0)) else 1
    tile = 128 if cc == (9, 0) else 64
    cap = k.size(1) - 1 - mixed
    minimum = 256 if tile == 128 else cap + 128
    if cap < 16 or cap % 16 or codes_k.size(1) % tile or minimum > codes_k.size(1) or (tile == 128 and cap > 128):
        raise ValueError("Invalid compact storage capacity or tile count")
    # The mixed tile and a pure padding tile can have different K scales.
    first_full = triton.cdiv(cap, tile) * tile
    if mixed == 4:
        k[:, :cap].copy_(codes_k[:, :cap])
        k[:, cap:-1].copy_(codes_k[:, cap:cap + 8:2])  # one per pair of the eight-row period
    else:
        k[:, :cap + 1].copy_(codes_k[:, :cap + 1])
    k[:, -1:].copy_(codes_k[:, first_full:first_full + 1])
    if v.dtype == torch.float8_e4m3fn:
        v.copy_(codes_v[..., :cap + 16])  # V is permuted within groups of 16
    else:
        v.copy_(codes_v[:, :cap + 1])


@triton.jit
def _expand_tiles(K, V, KOut, VOut, Lengths, SafeLengths, width, cap, groups: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr):
    # A long video reuses the same two tiles across hundreds of Q blocks.
    # Materialize each just once, using byte copies to preserve FP8 bits.
    b = tl.program_id(1)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // width
    mixed = cap + (row % 8) // 2 if groups == 4 else cap
    ki = tl.where(row >= TILE, cap + groups, tl.where(row < cap, row, mixed))
    k = tl.load(K + (b * (cap + groups + 1) + ki) * width + idx % width)
    vi = tl.minimum(idx % (2 * TILE), cap)
    v = tl.load(V + (b * width + idx // (2 * TILE)) * (cap + 16) + vi)
    tl.store(KOut + b * 2 * TILE * width + idx, k)
    tl.store(VOut + b * 2 * TILE * width + idx, v)
    if tl.program_id(0) == 0:
        tl.store(SafeLengths + b, tl.minimum(tl.load(Lengths + b), cap))


def _two_tiles(k, v, lengths, cap, groups, tile=64):
    b, _, heads, dim = k.shape
    ko = k.new_empty((b, 2 * tile, heads, dim))
    vo = v.new_empty((b, dim, heads, 2 * tile))
    safe = torch.empty_like(lengths)
    with torch.cuda.device(k.device):
        _expand_tiles[(heads * dim * 2 * tile // 1024, b)](k, v.view(torch.int8), ko, vo.view(torch.int8), lengths, safe,
                                                        heads * dim, cap, groups, tile, 1024)
    return ko, vo, safe


def fp8(out, q_pair, k_pair, v_pair, lengths, mode, *, logical_keys=None):
    """Sage2 buffered FP8 PV, NHD, per-warp (Blackwell) or per-thread (Ada and Hopper)."""
    q, qs = q_pair
    k, ks = k_pair
    v, vs, mean = v_pair
    b, rows, heads, dim = q.shape
    stored, kv_heads = k.shape[1:3]
    compact = logical_keys is not None
    keys = logical_keys if compact else stored
    cc = torch.cuda.get_device_capability(q.device)
    hopper = cc == (9, 0)
    gran = "thread" if cc in ((8, 9), (9, 0)) else "warp"
    qt, kt = (32, 4) if gran == "thread" else (4, 1)
    qb, kb = (64, 128) if hopper else (128, 64)
    cap = stored - kt - 1
    if compact and (mode != "repeated" or cap < 16 or cap % 16 or keys % kb or cap + 128 > keys
                    or (hopper and (cap > kb or not k.is_contiguous() or not v.is_contiguous()))):
        raise ValueError("Invalid compact FP8 bank")
    if hopper or cc in ((10, 0), (10, 3)):
        validate_fp8_tail(lengths, mode, b, q.device, keys)
    else:
        validate(lengths, mode, b, q.device)
    if not (q.is_cuda and q.dtype == k.dtype == torch.int8 and out.dtype in (torch.float16, torch.bfloat16)
            and v.dtype == torch.float8_e4m3fn and mean is None and dim in (64, 128)
            and min(b, rows, heads, keys, kv_heads) > 0 and supports_fp8(cc, keys) and not heads % kv_heads
            and k.shape == (b, stored, kv_heads, dim) and out.shape == q.shape
            and v.shape == (b, dim, kv_heads, cap + 16 if compact else triton.cdiv(keys, kb)*kb)
            and qs.shape == (b, heads, triton.cdiv(rows, qb)*qt) and ks.shape == (b, kv_heads, triton.cdiv(keys, kb)*kt)
            and vs.shape == (b, kv_heads, dim)
            and all(a.device == q.device and a.stride(-1) == 1 and a.data_ptr() % 16 == 0
                    and all(s % 16 == 0 for s in a.stride()[:3]) and sum((i - 1) * s for i, s in zip(a.shape, a.stride())) < 2**31
                    for a in (q, k, v, out))
            and all(a.is_contiguous() and a.device == q.device and a.dtype == torch.float32 for a in (qs, ks, vs))):
        raise ValueError("Unsupported packed Sage2 padding layout")
    if cc in ((10, 0), (10, 3)):
        from .sm100 import forward
        if compact:
            if cap > 64 or not k.is_contiguous() or not v.is_contiguous():
                raise ValueError("Compact SM100/103 banks require a contiguous one-tile prefix")
            k, v, lengths = _two_tiles(k, v, lengths, cap, kt)
        forward(q, k, v, out, qs, ks, vs, 0, False, 2, dim ** -0.5, False, lengths=lengths,
                repeated=mode == "repeated", logical_keys=keys)
        return out
    if hopper:
        if compact:
            k, v, lengths = _two_tiles(k, v, lengths, cap, kt, kb)
        torch.ops.sageattention_qattn_sm90.padded_fp8(
            q, k, v, out, qs, ks, vs, lengths, mode == "repeated", keys, dim ** -0.5)
        torch.autograd.graph.increment_version(out)
        return out
    # Short calls load the codes directly. For many queries, stage once
    # per call instead of repeating scattered loads in every CTA. The dense
    # repeated kernel reads only the prefix tile and one uniform tile when
    # live <= 64 and keys >= 192. Keep its original logical scale pitch.
    if compact and cap <= 64 and rows >= 1024 and k.is_contiguous() and v.is_contiguous():
        k, v, lengths = _two_tiles(k, v, lengths, cap, kt)
        compact = False
    scale = struct.unpack("<i", struct.pack("<f", dim ** -0.5))[0]
    _kernel(q.device, dim, out.dtype, gran, compact)((triton.cdiv(rows, 64), heads, b), (32, 4, 1),
        [q, k, v, out, qs, ks, vs, lengths, cap if compact else int(mode == "repeated"), rows, keys, heads // kv_heads,
         *q.stride()[:3], *k.stride()[:3], v.stride(0), v.stride(2), v.stride(1), *out.stride()[:3], scale],
        shared_mem=192 * dim, stream=torch.cuda.current_stream(q.device))
    torch.autograd.graph.increment_version(out)
    return out


@triton.jit
def _blocks(Q, K, V, QS, KS, Out, Lengths, rows, keys, heads, groups,
            qb, qt, qh, kb, kt, kh, vb, vt, vh, ob, ot, oh,
            D: tl.constexpr, M: tl.constexpr, Q_BLOCK: tl.constexpr, REPEAT: tl.constexpr,
            VARLEN: tl.constexpr, V_BITS: tl.constexpr, OUT_BITS: tl.constexpr, CAP: tl.constexpr, FUSE_Q: tl.constexpr = False):
    # The query programs and their scale blocks do not depend on lengths.
    first = tl.program_id(0) * M
    h = tl.program_id(1)
    b = tl.program_id(2)
    g = h // groups
    r = first + tl.arange(0, M)
    c = tl.arange(0, D)
    PREFIX_MASK: tl.constexpr = Lengths.dtype.element_ty == tl.uint8
    if PREFIX_MASK:
        # Staged self-attention already has one boolean row per item. Find
        # the last occupied tile here, without a separate reduction launch.
        mask = Lengths + b * keys
        prefix = keys
    else:
        prefix = tl.minimum(keys, tl.maximum(tl.load(Lengths + b), 0))
    q = tl.load(Q + b * qb + h * qh + r[:, None] * qt + c[None, :], r[:, None] < rows, 0)
    qblocks = tl.cdiv(rows, Q_BLOCK)
    kblocks = tl.cdiv(keys, 64)
    if FUSE_Q:
        # Preserve Sage2 per-block rounding. The complete Q scale block
        # belongs to this CTA and is never read back from global memory.
        x = q.to(tl.float32) * (1.44269504 * (D ** -0.5))
        qs = tl.max(tl.abs(x)) / 127.
        scaled = x / tl.where(qs > 0., qs, 1.)
        q = (scaled + 0.5 * tl.where(scaled >= 0., 1., -1.)).to(tl.int8)
    elif VARLEN:
        qs = tl.load(QS + (b * qblocks + first // Q_BLOCK) * heads + h)
    else:
        qs = tl.load(QS + (b * heads + h) * qblocks + first // Q_BLOCK)
    body = tl.cdiv(prefix, 64)
    if PREFIX_MASK:
        end = kblocks
        if tl.load(mask + (kblocks - 1) * 64) == 0:
            lo, hi = 0, kblocks - 1
            while lo < hi:
                mid = (lo + hi) // 2
                live = tl.load(mask + mid * 64) != 0
                lo = tl.where(live, mid + 1, lo)
                hi = tl.where(live, hi, mid)
            end = lo
        visible = keys
    elif REPEAT:
        copies = tl.maximum(0, keys // 64 - body)
        end = kblocks - tl.maximum(0, copies - 1)
        visible = keys
    else:
        end = body
        visible = prefix
    hi = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 1., tl.float32)
    acc = tl.zeros((M, D), tl.float32)
    for i in range(0, end):
        # Keep a partial final tile separately. Neither its dot product
        # nor its reduction is interchangeable with a full tile.
        if REPEAT:
            tile = tl.where(i > body, kblocks - 1, i)
        else:
            tile = i
        n = tile * 64 + tl.arange(0, 64)
        if CAP:
            ki = tl.where(tile * 64 >= CAP, CAP + 1, tl.minimum(n, CAP))
            vi = tl.minimum(n, CAP)
        else:
            ki, vi = n, n
        k = tl.load(K + b * kb + g * kh + ki[None, :] * kt + c[:, None], n[None, :] < visible, 0)
        if VARLEN:
            ks = tl.load(KS + (b * kblocks + tile) * (heads // groups) + g)
            score = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * qs * ks
        else:
            ks = tl.load(KS + (b * (heads // groups) + g) * kblocks + tile)
            score = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (qs * ks)
        if PREFIX_MASK:
            # Keep the byte mask in the score computation. Replacing it by
            # an integer length comparison can change Triton's FP16 dot order.
            if VARLEN:
                # The Turing reference reduces probabilities in the layout of
                # the broadcast mask. Keep both axes even for a single row.
                ptrs = tl.broadcast_to(mask + n[None, :], M, 64)
                keep = tl.load(ptrs, (r[:, None] < rows) & (n[None, :] < keys), 0) != 0
                score = tl.where(keep, score, -float("inf"))
            else:
                keep = tl.load(mask + n[None, :]) != 0
                score += tl.where(keep, 0., -1.e6)
        else:
            score = tl.where(n[None, :] < visible, score, -float("inf"))
        high = tl.maximum(hi, tl.max(score, 1))
        origin = tl.where(high == -float("inf"), 0., high) if PREFIX_MASK and VARLEN else high
        alpha = tl.math.exp2(hi - origin)
        p = tl.math.exp2(score - origin[:, None])
        total = tl.sum(p, 1)
        v = tl.load(V + b * vb + g * vh + vi[:, None] * vt + c[None, :], n[:, None] < visible, 0)
        if V_BITS:
            v = (v.to(tl.int32) << 16).to(tl.float32, bitcast=True)
        product = tl.dot(p.to(tl.float16), v.to(tl.float16), out_dtype=tl.float16)
        den = den * alpha + total
        acc = acc * alpha[:, None] + product
        if REPEAT:
            # Only FP32 additions remain. Preserve their order, including
            # when the suffix dominates the running maximum.
            if (i == body) & (copies > 1):
                for _ in range(1, copies):
                    den += total
                    acc += product
        hi = high
    if PREFIX_MASK and VARLEN:
        den = tl.where(den > 0., den, 1.)
    result = acc / den[:, None]
    if OUT_BITS:
        u = result.to(tl.uint32, bitcast=True)
        result = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).to(tl.uint16).to(tl.int16, bitcast=True)
    tl.store(Out + b * ob + h * oh + r[:, None] * ot + c[None, :], result, r[:, None] < rows)


def masked_per_block(out, q_pair, k_pair, v, mask, q_block=128):
    """Staged prefix mask over whole tiles. Unused rows must project to zero."""
    if (mask.dtype != torch.bool or mask.shape != (v.size(0), 1, v.size(1))
            or mask.device != out.device or not mask.is_contiguous() or v.size(1) % 64):
        raise ValueError("Expected a contiguous boolean prefix mask over complete 64-key tiles")
    return _per_block(out, q_pair, k_pair, v, mask.view(torch.uint8), "masked", q_block, None)


def per_block(out, q_pair, k_pair, v, lengths, mode, q_block=128, *, logical_keys=None):
    """NHD Sage2 block scales or Sage1 flattened rows with block-major scales."""
    validate(lengths, mode, out.size(0), out.device)
    return _per_block(out, q_pair, k_pair, v, lengths, mode, q_block, logical_keys)


def _per_block(out, q_pair, k_pair, v, lengths, mode, q_block, logical_keys, fuse_q=False):
    b, rows, heads, dim = out.shape
    _, stored, kv_heads, _ = v.shape
    keys = stored if logical_keys is None else logical_keys
    cap = 0 if logical_keys is None else stored - 1
    if logical_keys is not None and (mode != "repeated" or cap < 16 or cap % 16 or keys % 64 or cap + 128 > keys):
        raise ValueError("Invalid compact per-block bank")
    q, qs = q_pair[:2]
    k, ks = k_pair[:2]
    varlen = q.ndim == 3
    if varlen:
        q = q.view(out.shape)
        if not cap:
            k = k.view(v.shape)
    if not (out.is_cuda and out.dtype in (torch.float16, torch.bfloat16) and v.dtype in (torch.float16, torch.bfloat16)
            and q.shape == out.shape and k.shape == (b, stored + int(bool(cap)), kv_heads, dim)
            and v.shape == (b, stored, kv_heads, dim)
            and min(rows, keys, heads, kv_heads, b) > 0 and not heads % kv_heads and dim in (64, 128)
            and q.dtype == (out.dtype if fuse_q else torch.int8) and k.dtype == torch.int8 and q_block in (64, 128)
            and all(a.device == out.device and a.stride(-1) == 1 for a in (q, k, v))
            and out.stride(-1) == 1 and (fuse_q or qs.numel() == b*heads*triton.cdiv(rows, q_block))
            and ks.numel() == b*kv_heads*triton.cdiv(keys, 64)
            and all(a.is_contiguous() and a.device == out.device and a.dtype == torch.float32 for a in (qs, ks))):
        raise ValueError("Unsupported packed Sage block layout")
    turing = torch.cuda.get_device_capability(out.device)[0] < 8
    v_bits, out_bits = turing and v.dtype == torch.bfloat16, turing and out.dtype == torch.bfloat16
    # Match the reference reduction groups, including the 64-row masked path.
    m = q_block
    warps = 8 if m == 128 and dim == 128 else 4
    with torch.cuda.device(out.device):
        _blocks[(triton.cdiv(rows, m), heads, b)](
            q, k, v.view(torch.int16) if v_bits else v, qs, ks, out.view(torch.int16) if out_bits else out,
            lengths, rows, keys, heads, heads // kv_heads, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
            dim, m, q_block, mode == "repeated", varlen, v_bits, out_bits, cap, fuse_q, num_warps=warps, num_stages=1 if turing else 2)
    torch.autograd.graph.increment_version(out)
    return out


@triton.jit
def _exclude(K, V, KOut, VOut, Lengths, keys, width, TILE: tl.constexpr):
    b = tl.program_id(1)
    local = tl.program_id(0) * TILE + tl.arange(0, TILE)
    size = keys * width
    offset = b.to(tl.int64) * size + local
    stop = tl.maximum(0, tl.minimum(keys, tl.load(Lengths + b))) * width
    tl.store(KOut + offset, tl.load(K + offset, local < stop, 0), local < size)
    tl.store(VOut + offset, tl.load(V + offset, local < stop, 0), local < size)


def exclude_tail(k, v, lengths):
    """Zero ignored inputs before computing means and scales, including NaNs.
    Use one pass over 16-bit rows. Inputs may be borrowed or live in a cache.
    """
    validate(lengths, "masked", k.size(0), k.device)
    if not (k.is_cuda and k.shape == v.shape and k.device == v.device and k.dtype == v.dtype
            and k.dtype in (torch.float16, torch.bfloat16) and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("Expected contiguous NHD keys and values")
    b, keys, heads, dim = k.shape
    ko, vo = torch.empty_like(k), torch.empty_like(v)
    _exclude[(triton.cdiv(keys * heads * dim, 1024), b)](
        k.view(torch.int16), v.view(torch.int16), ko.view(torch.int16), vo.view(torch.int16),
        lengths, keys, heads * dim, 1024)
    return ko, vo


def kernel_for(q, k, v, layout, lengths, mode, causal=False, scale=None, lse=False):
    if (layout not in ("NHD", "HND") or q.ndim != 4 or k.ndim != 4 or v.shape != k.shape
            or not q.is_cuda or q.device != k.device or q.device != v.device or q.size(0) != k.size(0)
            or q.size(3) != k.size(3) or q.size(3) not in (64, 128) or min(*q.shape, *k.shape) < 1
            or q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or k.dtype != v.dtype
            or causal or lse or scale not in (None, q.size(3)**-0.5)):
        raise ValueError("Padded SageGP requires noncausal FP16/BF16 CUDA Q/K/V with default scale, width 64 or 128, without LSE")
    validate(lengths, mode, q.size(0), q.device)
    dim = 1 if layout == "HND" else 2
    if q.size(dim) % k.size(dim):
        raise ValueError("Query heads must be a multiple of key heads")
    cc = torch.cuda.get_device_capability(q.device)
    if cc < (7, 5):
        raise ValueError("SageGP padding needs SM75 or newer")
    if supports_fp8(cc, k.size(3-dim)):
        return "padding_fp8"
    return "padding_triton"


def attention(q, k, v, layout, lengths, mode, kernel):
    """Standalone packers. WanGP can also pass its already packed projections directly."""
    if layout == "HND":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    with torch.cuda.device(q.device):
        q, k, v = (t.contiguous() for t in (q, k, v))
        if mode == "masked":
            k, v = exclude_tail(k, v, lengths)
        out = torch.empty_like(q)
        if kernel == "padding_fp8":
            from sageattention.quant import per_channel_fp8, per_warp_int8
            mean = k.mean(1, keepdim=True)
            cc = torch.cuda.get_device_capability(q.device)
            if cc in ((8, 9), (9, 0)):
                from sageattention.triton.quant_per_thread import per_thread_int8
                qb, kb = (64, 128) if cc == (9, 0) else (128, 64)
                qi, qs, ki, ks = per_thread_int8(q, k, mean, tensor_layout="NHD", BLKQ=qb, WARPQ=qb//4, BLKK=kb, WARPK=kb)
            else:
                qi, qs, ki, ks = per_warp_int8(q, k, mean, tensor_layout="NHD", BLKQ=128, WARPQ=32, BLKK=64)
            if cc == (9, 0) and v.size(1) % 128:
                v = torch.nn.functional.pad(v, (0, 0, 0, 0, 0, -v.size(1) % 128))
            vp = per_channel_fp8(v, tensor_layout="NHD", scale_max=448.0 if cc == (9, 0) else 2.25, smooth_v=False)
            fp8(out, (qi, qs), (ki, ks), vp, lengths, mode)
        else:
            if torch.cuda.get_device_capability(q.device)[0] < 8:
                q, k = q.half(), k.half()
            try:
                from sageattention.triton.quant_per_block import per_block_int8
            except ImportError:  # SageAttention 1 on Turing
                from sageattention.quant_per_block import per_block_int8
            qi, qs, ki, ks = per_block_int8(q, k, k.mean(1, keepdim=True), tensor_layout="NHD")
            per_block(out, (qi, qs), (ki, ks), v, lengths, mode)
    return out.transpose(1, 2) if layout == "HND" else out


@lru_cache(None)
def _fused_cuda(device, per_thread):
    with torch.cuda.device(device):
        if per_thread:
            path = Path(__file__).parent / "sm89/cubins/repeated_thread.fatbin"
            if not path.is_file():
                return None
            return torch.cuda._utils._cuda_load_module(path.read_bytes(), ["repeated_fused"])["repeated_fused"]
        from .sm120.common import optional_image
        image = optional_image(device, "repeated_fused")
        return image.repeated_fused if image is not None else None


def fused_block(out, q, k_pair, v, lengths, mode, q_block=128):
    """SM80+ per-block packing with the original INT8 scales and FP16 P.V."""
    validate(lengths, mode, q.size(0), q.device)
    if q.ndim != 4 or torch.is_grad_enabled() or not q.is_contiguous() or not out.is_contiguous():
        raise ValueError("Expected contiguous NHD inference input")
    return _per_block(out, (q, k_pair[1]), k_pair, v, lengths, mode, q_block, None, fuse_q=True)


def repeated_fused(out, q, k_pair, v_pair, lengths, *, per_thread=False):
    """Repeated K/V suffix with query packing inside the attention kernel."""
    k, ks = k_pair
    v, vs, mean = v_pair
    _, rows, h, _ = q.shape
    keys = k.size(1)
    device = q.device
    if (
        device.type != "cuda"
        or not 1 <= h <= 65535
        or not rows
        or rows * h * 128 >= 2**31
        or keys * h * 128 >= 2**31
        or not 0 < keys <= 4096
        or keys % 64
        or mean is not None
        or torch.is_grad_enabled()
    ):
        raise ValueError("Invalid repeated attention input")
    for x, dt, shape in (
        (q, torch.bfloat16, (1, rows, h, 128)),
        (k, torch.int8, (1, keys, h, 128)),
        (v, torch.float8_e4m3fn, (1, 128, h, keys)),
        (out, torch.bfloat16, q.shape),
        (ks, torch.float32, (1, h, keys // 64 * (4 if per_thread else 1))),
        (vs, torch.float32, (1, h, 128)),
        (lengths, torch.int32, (1,)),
    ):
        if x.shape != shape or x.device != device or x.dtype != dt or not x.is_contiguous():
            raise ValueError(f"Expected contiguous {dt} {shape} on {device}")
    if any(x.data_ptr() % 16 for x in (q, k, v, out)):
        raise ValueError("Unaligned tensor")
    op = _fused_cuda(device, per_thread)
    if op is None:
        raise RuntimeError("Missing repeated_fused image")
    with torch.cuda.device(device):
        op(
            ((rows + 127) // 128, h, 1),
            (32, 4, 1),
            [q, k, v, out, ks, vs, lengths, rows, keys, h],
            shared_mem=32768,
            stream=torch.cuda.current_stream(),
        )
        torch.autograd.graph.increment_version(out)
    return out


def fused_layout(q,k,mode,granularity):
    """Select a packing contract before quantizing Q. Lengths stay on the GPU."""
    from .routes import winner
    if (q.dtype != torch.bfloat16 or not q.is_cuda or torch.is_grad_enabled() or
        torch.compiler.is_compiling() or not q.is_contiguous() or not k.is_contiguous()
        or q.data_ptr()%16 or k.data_ptr()%16):
        return False
    cc = torch.cuda.get_device_capability(q.device)
    if not winner(q.device,"fused_padding",q.size(1),k.size(1),q.size(2),k.size(2),q.size(3),mode,granularity):
        return False
    if granularity=="per_block":
        return cc[0] >= 8
    if q.size(0)!=1 or not hasattr(torch.cuda._utils,"_cuda_load_module"):
        return False
    if granularity=="per_thread" and cc!=(8,9) or granularity=="per_warp" and cc not in ((12,0),(12,1)):
        return False
    return _fused_cuda(q.device,granularity=="per_thread") is not None
