# Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Sage3 GP on compact grouped K/V with disjoint query ranges and learned sinks."""
from functools import lru_cache
from struct import Struct

import torch
import triton
import triton.language as tl

from . import _Launch, kernels, prepare
from ..common import cubin, optional_image
from ..routes import winner
from ..fast import _rotation, _signs

# One CTA covers 12 warps of 16 queries. Each 64 K or V rows use a
# 4096-byte FP4 record plus 512 E4M3 scales. Q uses 16-row records.
_ARGS = Struct("=6Q7i2f4x")
_POINTER = Struct("=Q")
_SELECT = Struct("=i").pack(1)
_HEAD_SELECT = Struct("=i").pack(2)
SAMPLE = 1536


class _AutoSink:
    """Choose on device, including during graph replay.

    A pilot scores the current input. Only the active path writes outputs.
    For large calls, compact uncertain rows by KV head and starting chunk,
    then replay the full calculation in the original key order.
    """
    def __init__(self, mod, *, length_arg=False):
        size = _ARGS.size + (2 if length_arg else 1) * _POINTER.size
        self.probe = _Launch(mod, "probe_sink", 512, size, 55680)
        self.full = _Launch(mod, "full_sink", 512, size, 55680)
        self.adaptive = _Launch(mod, "adaptive_sink", 512, size, 55680)
        self.select = _Launch(mod, "select_sink", 512, size, 55680)
        # Older images expose the launch-wide selector only.
        self.mixed = (_Launch(mod, "mixed_sink", 512, size, 55680)
                      if hasattr(mod, "mixed_sink") else None)
        self.repair = _Launch(mod, "repair_sink", 512, size, 55680)

    def __call__(self, tiles, heads, stream, args, device, length=None):
        n, tokens, _, _, _, first, ratio = _ARGS.unpack(args)[6:13]
        # Fixed launch dimensions, with at most 22 tile starts per 4096
        # keys. Counts are reset on the caller's stream on every replay.
        large = tokens >= 131072 and n*heads >= 262144
        if large:
            bands = (first % 4096 + (tiles-1)*192) // 4096 + 1
            buckets = bands*(heads // ratio)
            # Keep the original bucket offsets. A mixed pilot uses one
            # additional 32-bit risk score per head before the row lists.
            prefix = 2 + buckets + (heads if self.mixed is not None else 0)
            work = torch.empty(prefix + tiles*heads*192, device=device, dtype=torch.int32)
            work[:prefix].zero_()
            args = args[:-4] + (_HEAD_SELECT if self.mixed is not None else _SELECT)
        else:
            work = torch.zeros(1, device=device, dtype=torch.int32)
        if length is not None:
            args += _POINTER.pack(length.data_ptr())
        routed = args + _POINTER.pack(work.data_ptr())
        self.probe(4, heads, stream, routed)
        self.full(tiles, heads, stream, routed)
        self.adaptive(tiles, heads, stream, routed)
        if large:
            self.select(tiles, heads, stream, routed)
            if self.mixed is not None:
                self.mixed(tiles, heads, stream, routed)
            self.repair(min(22, tiles)*ratio, buckets, stream, routed)
        return work


@lru_cache(None)
def _load(device):
    path = cubin(device, "sage3/grouped")
    if not path.is_file():
        return None
    with torch.cuda.device(device):
        native = kernels(device)
        if native is None:
            return None
        try:
            mod = torch.cuda._utils._cuda_load_module(path.read_bytes())
        except RuntimeError as error:
            if any(reason in str(error).lower() for reason in
                   ("no kernel image", "invalid device image", "kernel image is invalid", "unsupported toolchain")):
                return None
            raise
        return (native, _Launch(mod, "grouped_sink", 512, _ARGS.size, 55680),
                _AutoSink(mod), _Launch(mod, "grouped_no_sink", 512, _ARGS.size, 55680))


def available(device, dtype, tokens, heads, kv_heads, dim):
    return (device.type == "cuda" and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))
            and dtype == torch.bfloat16 and dim == 128 and 8192 < tokens <= 1048576
            and 0 < kv_heads <= heads <= 1024 and heads % kv_heads == 0
            and tokens * kv_heads * dim < 2**31  # _center uses 32-bit NHD offsets
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and hasattr(torch.cuda._utils, "_cuda_load_module") and _load(device) is not None)


@triton.jit
def _sample(Q, K, A, B, M, N, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, LIVE=None, REPEAT=None):
    if LIVE is not None:
        N = tl.maximum(1, tl.minimum(N, tl.load(LIVE)))
    # A group's queries share ONE rotation, equalization and key feedback
    # matrix. Interleave heads in its calibration sample, never expand KV.
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    i = (r * (M - 1) + (S - 1) // 2) // (S - 1)
    j = (r * (N - 1) + (S - 1) // 2) // (S - 1)
    q = tl.load(Q + ((i[:, None].to(tl.int64) * H + h) * R + r[:, None] % R) * 128 + d[None, :])
    if REPEAT is not None:
        j = tl.minimum(j, tl.load(REPEAT))
    if LIVE is not None:
        k = tl.load(K + (j[:, None] * H + h) * 128 + d[None, :], tl.load(LIVE)>0, other=0.)
    else:
        k = tl.load(K + (j[:, None] * H + h) * 128 + d[None, :])
    off = (r[:, None] * H + h) * 128 + d[None, :]
    tl.store(A + off, q)
    tl.store(B + off, k)


@triton.jit
def _shift(Q, MEAN, SINK, Y, N, H: tl.constexpr, R: tl.constexpr):
    # K was centered before the rotation. Shift the zero-value sink by
    # exactly the same logit offset, before the kernel recycles the query.
    h = tl.program_id(1)
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    d = tl.arange(0, 128)
    mean = tl.load(MEAN + h // R * 128 + d)
    q = tl.load(Q + (r[:, None] * H + h) * 128 + d[None, :], r[:, None] < N, other=0.)
    offset = tl.sum(q.to(tl.float32) * mean[None, :], 1)
    bias = tl.load(SINK + h)
    shift = (bias - offset * 0.08838834764831845) * 1.4426950408889634
    tl.store(Y + h * N + r, shift, r < N)


@lru_cache(256)
def _query_rows(device, heads, length):
    """Fill the final SM wave without increasing scratch or launch count.

    Each block covers 192 queries of one head. Its 512 threads use the SM's
    register file, so a wave is one block per SM. Keep the 192-row boundaries
    intact because they also select the first chunk of keys to visit.
    """
    cap = max(1, (24576 * 64 // heads) // 192)
    tiles = (length + 191) // 192
    if tiles <= cap:
        return cap * 192
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    calls = (tiles + cap - 1) // cap
    def cost(size):
        full, last = divmod(tiles, size)
        return full * ((size * heads + sms - 1) // sms) + (last * heads + sms - 1) // sms
    return 192 * min(range((tiles + calls - 1) // calls, cap + 1), key=cost)


def _check_nhd(x, device):
    if (x.ndim != 4 or x.size(0) != 1 or x.size(3) != 128 or not x.size(1)
            or x.device != device or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.data_ptr() % 16):
        raise ValueError("Expected aligned, contiguous BF16 input [1, rows, heads, 128] on the same GPU")


@lru_cache(None)
def _short_grid(device, sink, rows=64, lengths=False):
    mod = optional_image(device, "sage3/valid_grouped" if lengths else "sage3/grouped_tail")
    name = ("compact" if rows == 64 else "medium") + ("_sink" if sink else "_plain")
    if mod is not None and hasattr(mod, name):
        return _Launch(mod, name, (rows//16+4)*32, _ARGS.size + (8 if lengths else 0), 55680)


def _split_grid(bank, tiles, stream, args, n, sink, tail, *, valid=None):
    small = _short_grid(bank.k.device, sink, lengths=valid is not None)
    if small is None:
        return False
    main = max(0, tiles-tail)
    extra = b"" if valid is None else Struct("=Q").pack(bank.length.data_ptr())
    if main:
        op = valid if valid is not None else (bank.launch if sink else bank.no_sink)
        op(main, bank.heads, stream, args + extra)
    # Reuse the selector field only on this separate non-selective grid.
    small((n-main*192+63)//64, bank.heads, stream, args[:-4]+Struct("=i").pack(main*3)+extra)
    return True


class GroupedKV:
    """One prepared KV group. query_sample is a small post-RoPE NHD range.

    attend_ consumes contiguous BF16 NHD query ranges in place, in any
    order. first is the range's original sequence position. sink_lse is
    the natural-log total mass of the zero-valued sinks per query head.
    """
    def __init__(self, query_sample, key, value, *, _bank=None):
        device = key.device
        for x in (query_sample, key, value):
            _check_nhd(x, device)
        if key.shape != value.shape or query_sample.size(1) > 1048576:
            raise ValueError("Incompatible K/V shapes or oversized calibration sample")
        _, self.tokens, self.kv_heads, _ = key.shape
        self.heads = query_sample.size(2)
        if _bank is None and not available(device, key.dtype, self.tokens, self.heads, self.kv_heads, 128):
            raise ValueError("Grouped Sage3 GP is unavailable for this configuration")
        self.ratio = self.heads // self.kv_heads
        self.native, self.launch, self.auto_sink, self.no_sink = _load(device)
        stream = torch.cuda.current_stream(device).cuda_stream
        count = (self.tokens + 63) // 64
        self.v = torch.empty((self.kv_heads, count, 4608), dtype=torch.uint8, device=device)
        self.k = torch.empty_like(self.v)
        live, repeat = None, None
        if _bank is not None:
            self.tokens, live, repeat, pack_lengths, packer = _bank
        samples = SAMPLE if self.tokens >= 16384 else 1024
        a = key.new_empty((1, samples, self.kv_heads, 128))
        b = torch.empty_like(a)
        _sample[(samples // 32, self.kv_heads)](query_sample, key, a, b, query_sample.size(1), self.tokens,
                                              self.kv_heads, self.ratio, samples, live, repeat)
        # Short compact banks may be smaller than the calibration workspace.
        scratch = self.v if count*4608 >= samples*512 else self.v.new_empty(self.kv_heads*samples*512)
        workspace = self.k if count*4608 >= 6*128*128*4 else self.k.new_empty(self.kv_heads*6*128*128*4)
        sq, sk, self.mean, qs, ks = prepare.moments(a, b, 0, scratch, _signs(device), _rotation(device),
                                                   count=samples, gram=True, it=12, local=9, workspace=workspace)
        # Only the small calibration state is copied to each query head.
        self.spread = sq.repeat_interleave(self.ratio, dim=0)
        self.signs = qs.repeat_interleave(self.ratio, dim=0)
        encoder = self.native if _bank is None else packer
        order, control = ("Direct", 0) if _bank is None else ("Length", pack_lengths.data_ptr())
        encoder.pack(key, self.mean, ks, sk, self.k, 5, order, control, stream)
        self.anchor = value.new_empty((self.kv_heads, 128))
        prepare._center[(self.kv_heads, 8)](value, self.anchor, 0, self.tokens, self.kv_heads, 1024, 1., live, repeat, num_warps=4)
        encoder.encode(value, self.v, self.anchor, 8, .05, order, control, stream)

    def attend_(self, query, first=0, sink_lse=None, *, tail_tiles=None, tile_rows=None):
        if tail_tiles is not None and (type(tail_tiles) is not int or tail_tiles < 0):
            raise ValueError("Invalid grouped tail tile count")
        if tile_rows is not None and (tile_rows not in (64,128,192) or tail_tiles is not None):
            raise ValueError("Request a single grid size or a tail split")
        return self._attend(query, first, sink_lse, None, tail_tiles, tile_rows)

    def _attend(self, query, first, sink_lse, layout, tail_tiles=None, tile_rows=None):
        _check_nhd(query, self.k.device)
        if query.size(2) != self.heads or first < 0 or first + query.size(1) >= 2**31:
            raise ValueError("Invalid grouped query heads or row range")
        if sink_lse is not None:
            if sink_lse.shape != (self.heads,) or sink_lse.device != query.device:
                raise ValueError("Expected one sink log mass per query head on the query device")
            sink_lse = sink_lse.float().contiguous()
        stream = torch.cuda.current_stream(query.device).cuda_stream
        # Bound temporary Q codes independently of the caller's row plan.
        # At 64 heads the largest packed slice occupies 108 MiB.
        rows = _query_rows(query.device, self.heads, query.size(1))
        for start in range(0, query.size(1), rows):
            q = query[:, start:start + rows]
            n = q.size(1)
            nq = (n + 127) // 128
            packed = torch.empty((self.heads, nq * 8, 1152), dtype=torch.uint8, device=query.device)
            shift = None
            if sink_lse is not None:
                shift = torch.empty((self.heads, n), dtype=torch.float32, device=query.device)
                _shift[(triton.cdiv(n, 32), self.heads)](
                    q, self.mean, sink_lse, shift, n, self.heads, self.ratio)
            self.native.pack(q, None, self.signs, self.spread, packed, 5, "Direct", 0, stream)
            args = _ARGS.pack(packed.data_ptr(), self.k.data_ptr(), self.v.data_ptr(), self.anchor.data_ptr(),
                              q.data_ptr(), shift.data_ptr() if shift is not None else 0, n, self.tokens, self.heads,
                              nq, (self.tokens+63)//64, start + first, self.ratio, 1.5, 6.72)
            tiles = (n + 191) // 192
            # A four-tile pilot only pays off for long queries and long KV.
            if layout is not None:
                layout(tiles, stream, args, start, n, sink_lse is not None)
            elif sink_lse is not None and n >= 4096 and self.tokens >= 65536 and tile_rows is None and tail_tiles is None:
                self.auto_sink(tiles, self.heads, stream, args, query.device)
            else:
                sink = sink_lse is not None
                from ..routes import grouped_rows
                pos = start + first
                if tile_rows == 128 and pos%4096 + (tiles-1)*192 >= 4096:
                    raise ValueError("128-row grid would change the diagonal visit order")
                size = tile_rows or (192 if tail_tiles is not None else grouped_rows(
                    n,self.heads,pos,torch.cuda.get_device_properties(query.device).multi_processor_count))
                if size < 192:
                    op = _short_grid(query.device,sink,size)
                    if op is None:
                        raise RuntimeError("Missing grouped FP4 short grid")
                    op((n+size-1)//size,self.heads,stream,args)
                else:
                    tail = (winner(query.device, "grouped", n, self.tokens, self.heads, self.kv_heads,
                                   pos, int(sink)) if tail_tiles is None and tile_rows is None else tail_tiles)
                    if not tail or not _split_grid(self, tiles, stream, args, n, sink, tail):
                        (self.launch if sink else self.no_sink)(tiles, self.heads, stream, args)
            del packed, shift
        torch.autograd.graph.increment_version(query)
        return query
