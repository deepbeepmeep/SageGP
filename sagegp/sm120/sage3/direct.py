# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Explicit single-grid and high precision conditioning kernels for SM120/121."""

from functools import lru_cache
from struct import Struct

import torch
import triton
import triton.language as tl

from . import _DENSE, _Launch, kernels, prepare
from .attention import _plan, _pack
from .layouts import PrefixKV
from ..common import optional_image
from ..fast import _rotation, _signs, can_use_dense_fp4

_EXTRA = Struct("=2Q")


@lru_cache(None)
def _core(device, stage, name):
    mod = optional_image(device, "sage3/condition" if stage == "exact" else "sage3/direct")
    if mod is None:
        raise RuntimeError("Missing SM120 direct attention image")
    wide = name.startswith("wide")
    shared = 74368 if wide else (72064 if name == "prefix" else 55680) + (18432 if stage == "deep" else 0)
    return _Launch(
        mod, stage + "_" + name, 384 if wide else 512, _DENSE.size + (_EXTRA.size if stage == "exact" else 0), shared
    )


@triton.jit
def _condition(Q, K, Mean, Out, n, heads, D: tl.constexpr, M: tl.constexpr):
    # Compute q.(k-mean) on the first 64 keys before FP4 packing errors.
    # The destination has 64 or 128 FP32 words per row and head. Each
    # consuming warp reads only the two rows its quad ultimately owns.
    h = tl.program_id(1)
    rows = tl.program_id(0) * M + tl.arange(0, M)
    keys = tl.arange(0, 64)
    d = tl.arange(0, D)
    q = tl.load(Q + (rows[:, None] * heads + h) * D + d[None, :], rows[:, None] < n, 0)
    k = tl.load(K + (keys[:, None] * heads + h) * D + d[None, :])
    mean = tl.load(Mean + h * D + d)
    z = tl.dot(q, tl.trans(k)) - tl.sum(q.to(tl.float32) * mean[None, :], 1)[:, None]
    tl.store(Out + (rows[:, None] * heads + h) * (D // 2) + keys[None, :], z * 64.0, rows[:, None] < n)


def _launch(stage, name, x, y, z, value, out, anchor, n, ratio, stream):
    t, heads, width = out.shape[1:]
    h = heads * (width // 128)
    tile = 128 if width == 256 else 192
    payload = _DENSE.pack(
        x.data_ptr(),
        y.data_ptr(),
        z.data_ptr(),
        value.data_ptr(),
        out.data_ptr(),
        t,
        n,
        h,
        (t + 127) // 128,
        (n + 63) // 64,
        0,
        0.0,
        ratio,
        1.0,
        1.58,
        52.0,
        6.8,
    )
    if stage == "exact":
        payload += _EXTRA.pack(anchor.data_ptr(), 0)
    _core(x.device, stage, name)((t + tile - 1) // tile, heads, stream, payload)
    torch.autograd.graph.increment_version(out)
    return out


def _scores(q, k, mean, out):
    _, n, h, d = q.shape
    _condition[(triton.cdiv(n, 64), h)](q, k, mean, out.view(torch.float32), n, h, d, 64, num_warps=4)
    torch.autograd.graph.increment_version(out)


def prefix(q, pq, k, v, *, mass=0.272):
    """Split K/V banks, including preparation. Keep original values and scores for the leading tile."""
    if k.shape != v.shape or k.size(1) != q.size(1) + pq.size(1) or any(not x.is_contiguous() for x in (q, pq, k, v)):
        raise ValueError("Expected complete K/V and contiguous NHD query segments")
    p = pq.size(1)
    bank = PrefixKV(q, pq, k[:, p:], v[:, p:], prefix_kv=(k[:, :p], v[:, :p]), leading_scores=True)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    x = torch.empty((bank.heads, (q.size(1) + 127) // 128 * 8, 1152), dtype=torch.uint8, device=q.device)
    bank.native.pack(q, None, bank.signs, bank.spread, x, bank.mode, "Direct", 0, stream)
    out = torch.empty_like(q)
    _scores(q, k, bank.mean, out)
    return _launch("exact", "prefix", x, bank.k, bank.v, bank.first, out, bank.anchor, bank.n, mass, stream)


def dense(q, k, v, conditioning, *, stage="single", mass=None, out=None):
    """Each call always launches the requested native path, or raises."""
    if not can_use_dense_fp4(q, k, v, conditioning, out) or (out is not None and stage=="exact"):
        raise ValueError("Expected aligned contiguous BF16 self attention")
    layout, p = conditioning
    if not (
        (layout in ("image", "video", "prefix") and stage in ("single", "deep"))
        or (layout in ("prefix", "wide") and stage == "exact")
    ):
        raise ValueError("Unsupported direct-grid launch")
    _, n, heads, d = q.shape
    h = heads * (d // 128)
    wide = d == 256
    views = [x.view(1, n, h, 128) for x in (q, k, v)]
    a, b, c = views
    pad = (-n) % 128
    visual = layout in ("image", "video")
    order = ("Mixed" if layout == "video" and pad >= 16 else "Stripe") if visual else "Direct"
    mode, trials, params = _plan(n, layout)
    native = kernels(q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    x, y, z, mean = _pack(
        native, a, b, layout, p, order, mode, params, _signs(q.device), _rotation(q.device), stream, return_mean=True
    )
    if stage == "exact":
        out = torch.empty_like(q)
        _scores(q, k, mean, out)
        anchor = mean.view(torch.bfloat16).view(-1)[: h * 128].view(h, 128)
    else:
        del mean
        if out is None:
            out = torch.empty_like(q)
        anchor = out[0, 0]
        if visual and pad < 16:
            prepare._grouped[(h,)](
                a,
                b,
                out[0, 1:].view(torch.float32),
                n,
                h,
                64,
                0.36,
                1.1,
                1.48,
                6.68,
                1,
                0.06,
                192,
                num_warps=4,
                num_stages=1,
            )
    prepare._center[(h, 8)](
        c, anchor, p, n, h, 1024, 0.75 if visual else 1.0, CTA_ROWS=0 if stage == "exact" else 192, num_warps=4
    )
    torch.autograd.graph.increment_version(anchor)
    native.encode(c, z, anchor, trials, 0.20 if layout == "prefix" else 0.05, order, x.data_ptr(), stream)
    name = "visual" if visual else layout
    if (visual or wide) and pad < 16:
        name += "_tail"
    if mass is None:
        mass = 0.275 if wide else 0.272
    return _launch(stage, name, x, y, z, c, out, anchor, n, mass, stream)
