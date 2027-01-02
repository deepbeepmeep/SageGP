# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Explicit FP4 layouts for fixed-capacity graphs. All tensors are NHD except masks."""

from functools import lru_cache
from struct import Struct

import torch

from . import _DENSE, _PACK, _VALUE, _Kernels, _Launch, kernels, prepare
from .attention import _plan
from .grouped import GroupedKV, _AutoSink, _ARGS, _check_nhd, _load, _short_grid, _split_grid
from ..fast import _rotation, _signs
from ..common import optional_image as _image
from ..routes import winner, grouped_rows
from ...calibration import short_mask as short_mask

_EXTRA = Struct("=2Q3q8iQ")
_PTR = Struct("=Q")
_PARTS = Struct("=Q2i")


@lru_cache(None)
def _valid(device):
    image = _image(device, "sage3/valid_grouped")
    if image is None:
        return None
    size = _ARGS.size + _PTR.size
    return (_Launch(image, "grouped_no_sink", 512, size, 55680),
            _Launch(image, "grouped_sink", 512, size, 55680),
            _AutoSink(image, length_arg=True))


@lru_cache(None)
def _parts(device):
    image = _image(device, "sage3/parts")
    if image is None:
        raise RuntimeError("Missing FP4 key-range kernels")
    size = _ARGS.size + _EXTRA.size + _PARTS.size
    return _Launch(image, "partial_keys", 512, size, 55680), _Launch(image, "merge_keys", 256, size)


@lru_cache(None)
def _packers(device):
    image = _image(device, "sage3/length_pack")
    return _Kernels(image, None) if image is not None else None


@lru_cache(None)
def _repeat(device, sink):
    image = _image(device, "sage3/repeat")
    if image is None:
        return None
    return _Launch(image, "repeat_sink" if sink else "repeat_plain", 512, _ARGS.size + _EXTRA.size, 55680)


@lru_cache(None)
def _peak(device):
    return _Launch(_image(device, "sage3/layouts"), "bias_peak", 32, _ARGS.size + _EXTRA.size + 8)


@lru_cache(None)
def _layouts(device):
    image = _image(device, "sage3/layouts")
    if image is None:
        return None
    return {
        (small, sink): _Launch(
            image,
            ("tail" if small else "layout") + ("_sink" if sink else "_plain"),
            256 if small else 512,
            _ARGS.size + _EXTRA.size,
            55680,
        )
        for small in (False, True)
        for sink in (False, True)
    }


def _length(lengths, device):
    if lengths.device != device or lengths.shape != (1,) or lengths.dtype != torch.int32 or not lengths.is_contiguous():
        raise ValueError("Expected one contiguous CUDA int32 length for this bank")


def _check_shapes(q, k, v):
    for x in (q, k, v):
        _check_nhd(x, q.device)
    if (
        k.shape != v.shape
        or not 1 <= k.size(2) <= q.size(2) <= 1024
        or q.size(2) % k.size(2)
        or max(q.size(1), k.size(1)) > 1048576
        or k.numel() >= 2**31
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        raise ValueError("Expected inference tensors with compatible query and KV heads")


class LayoutKV(GroupedKV):
    """Reusable compact K/V for arbitrary query ranges. Snapshot the lengths at preparation.

    Repeated mode takes full rows or a compact bank ending with a complete
    identical 64-key tile after the mixed tile. logical_keys counts all copies.
    The caller guarantees identical projected K and V in the repeated region.
    """

    def __init__(self, query_sample, key, value, lengths=None, *, repeated=False, logical_keys=None):
        _check_shapes(query_sample, key, value)
        device = key.device
        capacity = key.size(1)
        n = capacity if logical_keys is None else logical_keys
        if not isinstance(n, int) or not capacity <= n <= 1048576 or n * key.size(2) * 128 >= 2**31:
            raise ValueError("Invalid logical bank size")
        if (n != capacity and not repeated) or (repeated and (not torch.is_tensor(lengths) or n % 64 or capacity % 64)):
            raise ValueError("A compact repeated bank needs lengths and whole 64-row tiles")
        if lengths is not None:
            _length(lengths, device)
        self.ops = _layouts(device)
        packer = _packers(device)
        if self.ops is None or packer is None or _load(device) is None:
            raise RuntimeError("Missing grouped FP4 layout images")
        self.repeated = repeated
        if lengths is None:
            physical = torch.full((1,), capacity, dtype=torch.int32, device=device)
        else:
            physical = lengths.clamp(0, capacity)
        if repeated:
            # One complete representative tile beyond the mixed prefix tile.
            repeat = physical.clamp_max(capacity - 1)
            physical = (((physical + 63) // 64 + 1) * 64).clamp_max(capacity)
            live = None
        else:
            repeat = None
            live = physical
        self.length = physical
        super().__init__(query_sample, key, value, _bank=(n, live, repeat, physical, packer))

    def attend_(
        self,
        query,
        first=0,
        sink_lse=None,
        *,
        mask=None,
        window=(-1, -1),
        causal=False,
        alignment=None,
        tail_tiles=0,
        key_splits=1,
        reuse_repeat=None,
        valid_grouped=None,
    ):
        """Mask shape broadcastable to [heads, queries, keys], True includes.
        Window limits are inclusive around query index + alignment (defaults
        to first). A positive tail_tiles splits that many final 192-row CTAs
        into 64-row CTAs while preserving the original diagonal visit order.
        key_splits > 1 instead runs independent ranges with FP32 merging.
        This deterministic mode changes reduction order and is explicit only.
        """
        if (
            not isinstance(key_splits, int)
            or not 1 <= key_splits <= min(16, (self.tokens + 63) // 64)
            or key_splits > 1
            and not tail_tiles
        ):
            raise ValueError("Select one or more tail tiles and no more ranges than key tiles")
        left, right = window
        offset = first if alignment is None else alignment
        if (
            not all(isinstance(x, int) for x in (left, right, first, offset, tail_tiles))
            or min(left, right) < -1
            or max(left, right) >= 2**31
            or tail_tiles < 0
            or abs(offset) + query.size(1) + self.tokens >= 2**31
            or torch.is_grad_enabled()
        ):
            raise ValueError("Invalid inference window or tail layout")
        if causal:
            right = 0
        kind, strides, ptr, item = 0, (0, 0, 0), 0, 0
        if mask is not None:
            kinds = {torch.bool: 1, torch.float32: 2, torch.bfloat16: 3, torch.float16: 4}
            if mask.device != self.k.device or mask.dtype not in kinds:
                raise ValueError("Use a boolean inclusion or floating logit mask on the bank device")
            if mask.ndim == 4 and mask.size(0) == 1:
                mask = mask[0]
            m = mask.expand(self.heads, query.size(1), self.tokens)
            kind, strides, ptr, item = kinds[mask.dtype], m.stride(), m.data_ptr(), m.element_size()

        def run(tiles, stream, args, start, n, sink):
            main = max(0, tiles - tail_tiles)
            info = (
                self.length.data_ptr(),
                ptr + start * strides[1] * item,
                *strides,
                kind,
                left,
                right,
                self.k.size(1),
            )
            peak = 0
            if kind >= 2:
                maxima = torch.empty((self.heads, n), dtype=torch.float32, device=self.k.device)
                peak = maxima.data_ptr()
                params = _EXTRA.pack(*info, 0, 0, self.repeated, offset + start, 0)
                _peak(self.k.device)(n, self.heads, stream, args + params + _PTR.pack(peak))

            def packet(base):
                return args + _EXTRA.pack(*info, base, 0, self.repeated, offset + start, peak)

            simple = not tail_tiles and not kind and left == right == -1
            shape = (n, self.tokens, self.heads, self.kv_heads, start + first, int(sink), self.k.size(1))
            if simple and not self.repeated and (valid_grouped if valid_grouped is not None else
                                                  winner(self.k.device, "valid", *shape)):
                valid = _valid(self.k.device)
                if valid is not None:
                    if sink and n >= 4096 and self.tokens >= 65536:
                        valid[2](tiles, self.heads, stream, args, self.k.device, self.length)
                    else:
                        rows = grouped_rows(n, self.heads, start + first,
                                            torch.cuda.get_device_properties(self.k.device).multi_processor_count)
                        # Explicit valid_grouped=True forces the original 192-row grid for comparisons.
                        op = (_short_grid(self.k.device, sink, rows, lengths=True)
                              if rows < 192 and valid_grouped is None else None)
                        if rows == 192 and valid_grouped is None:
                            tail = winner(self.k.device, "grouped", *shape[:6])
                            if tail and _split_grid(self, tiles, stream, args, n, sink, tail, valid=valid[int(sink)]):
                                return
                        grid = (n + rows - 1) // rows if op is not None else tiles
                        (op or valid[int(sink)])(grid, self.heads, stream, args + _PTR.pack(self.length.data_ptr()))
                    return
            if simple and self.repeated and self.tokens <= 4096 and (
                    reuse_repeat if reuse_repeat is not None else winner(self.k.device, "repeat4", *shape)):
                launch = _repeat(self.k.device, sink)
                if launch is not None:
                    launch(tiles, self.heads, stream, packet(0))
                    return
            if main:
                self.ops[False, sink](main, self.heads, stream, packet(0))
            if main == tiles:
                return
            rows = n - main * 192
            if key_splits == 1:
                self.ops[True, sink]((rows + 63) // 64, self.heads, stream, packet(main * 3))
                return
            partial, merge = _parts(self.k.device)
            # Only the selected final wave stores independent FP32 results.
            tmp = torch.zeros((key_splits, self.heads, rows, 132), device=self.k.device, dtype=torch.float32)
            data = packet(main) + _PARTS.pack(tmp.data_ptr(), key_splits, 0)
            partial((tiles - main) * key_splits, self.heads, stream, data)
            merge((rows + 7) // 8, self.heads, stream, data)

        return self._attend(query, first, sink_lse, run)


def attention(
    q,
    k,
    v,
    lengths=None,
    *,
    repeated=False,
    logical_keys=None,
    sink_lse=None,
    mask=None,
    window=(-1, -1),
    causal=False,
    first=0,
    alignment=None,
    tail_tiles=0,
    key_splits=1,
):
    """Batched explicit route. No expansion along the head or sequence dimensions."""
    if (
        q.ndim != 4
        or q.size(0) == 0
        or q.size(0) != k.size(0)
        or k.shape != v.shape
        or (lengths is not None and (lengths.shape != (q.size(0),) or not lengths.is_contiguous()))
    ):
        raise ValueError("Invalid batched FP4 layout")
    if mask is not None and mask.ndim == 4 and mask.size(0) not in (1, q.size(0)):
        raise ValueError("Invalid mask batch")
    out = q.clone(memory_format=torch.contiguous_format)
    for b in range(q.size(0)):
        span = slice(b, b + 1)
        bank = LayoutKV(
            q[span],
            k[span],
            v[span],
            None if lengths is None else lengths[span],
            repeated=repeated,
            logical_keys=logical_keys,
        )
        local = mask[b] if mask is not None and mask.ndim == 4 and mask.size(0) > 1 else mask
        bank.attend_(
            out[span],
            first,
            sink_lse,
            mask=local,
            window=window,
            causal=causal,
            alignment=alignment,
            tail_tiles=tail_tiles,
            key_splits=key_splits,
        )
    return out


@lru_cache(None)
def _bucket(device, small):
    image = _image(device, "sage3/bucket")
    if image is None:
        return None
    return _Launch(image, "bucket_small_anchor" if small else "bucket_joint_anchor", 512, _DENSE.size + 8, 55680)


def supports_bucket(device, capacity):
    """Eligible 128-row capacity. All live counts must select the same calibration."""
    return (
        capacity % 128 == 0
        and 8192 < capacity <= 1048576
        and capacity not in (9216, 16384, 24576)
        and _packers(device) is not None
        and kernels(device) is not None
        and _bucket(device, 9216 <= capacity < 16384) is not None
    )


def joint_bucket(q, k, v, prefix, lengths, *, recycle_q=False, variable_prefix=False):
    """Joint self-attention over a graph bucket. The caller guarantees
    capacity-127 <= lengths[0] <= capacity and a real conditioning prefix.
    Invalid output queries are zero. The first 576 queries retain the
    original 512-key local high-precision correction. For a changing
    text prefix and a fixed media extent, prefix denotes the prefix at
    full capacity. Prefix rows must stay first, with 1..512 live rows.
    """
    _check_shapes(q, k, v)
    device = q.device
    _length(lengths, device)
    n, h = q.shape[1:3]
    if q.shape != k.shape or not 1 <= prefix <= 512 or not supports_bucket(device, n):
        raise ValueError("Unsupported joint graph bucket")
    native, encoder = kernels(device), _packers(device)
    stream = torch.cuda.current_stream(device).cuda_stream
    mode, trials, params = _plan(n, "joint")
    # The bucket kernel borrows the V anchor directly. No extra Q tile.
    if recycle_q and any(torch._C._overlaps(q, x) for x in (k, v)):
        raise ValueError("Recycling requires independent Q storage")
    nq, nb = n // 128, n // 64
    key = torch.empty((h, nb, 4608), dtype=torch.uint8, device=device)
    val = torch.empty_like(key)
    sq, sk, mean, qs, ks = prepare.moments(
        q,
        k,
        prefix,
        val,
        _signs(device),
        _rotation(device),
        workspace=key if params["gram"] else None,
        live=lengths,
        dynamic_prefix=variable_prefix,
        **params,
    )
    query = torch.empty((h, nq * 8, 1152), dtype=torch.uint8, device=device)
    native.pack(q, None, qs, sq, query, mode, "Direct", 0, stream)
    encoder.pack(k, mean, ks, sk, key, mode, "Length", lengths.data_ptr(), stream)
    # The K pack has consumed its FP32 mean. Reuse that small buffer.
    anchor = mean.view(torch.bfloat16).view(-1)[:h*128].view(h, 128)
    prepare._center[(h, 8)](v, anchor, prefix, n, h, 1024, 0.75, lengths, DYNAMIC_PREFIX=variable_prefix, num_warps=4)
    encoder.encode(v, val, anchor, trials, 0.05, "Length", lengths.data_ptr(), stream)
    del qs, ks, sq, sk, mean
    out = q if recycle_q else torch.empty_like(q)
    prepare.local(q, k, v, out, 3, (64, 64, 4, 3))
    args = _DENSE.pack(
        query.data_ptr(),
        key.data_ptr(),
        val.data_ptr(),
        anchor.data_ptr(),
        out.data_ptr(),
        n,
        n,
        h,
        nq,
        nb,
        nb,
        0.0,
        3.0,
        1.0,
        1.58,
        52.0,
        6.8,
    )
    _bucket(device, 9216 <= n < 16384)((n + 191) // 192, h, stream, args + _PTR.pack(lengths.data_ptr()))
    torch.autograd.graph.increment_version(out)
    return out


@lru_cache(None)
def _prefix_pack(device, mode):
    mod = _image(device, "sage3/prefix_pack")
    if mod is None:
        raise RuntimeError("Missing FP4 prefix packer")
    return (
        _Launch(mod, "prefix_key" + str(mode), 128, _PACK.size + 4),
        _Launch(mod, "prefix_value", 256, _VALUE.size + 4),
    )


class PrefixKV:
    """Rectangular short-prefix attention with the existing BF16 V correction.
    Pass either complete K/V, or just the body with prefix_kv=(K,V).
    The separate packer never concatenates full banks. Keep only the first
    64 original values alongside the packed cache. Body queries never need
    prefix output rows. Rebuild when calibration input or the bank changes.
    """

    def __init__(self, query, prefix_query, key, value, *, prefix_kv=None, leading_scores=False):
        _check_shapes(query, key, value)
        device = key.device
        _check_nhd(prefix_query, device)
        self.heads = h = key.size(2)
        p = prefix_query.size(1)
        prefix_key = None
        if prefix_kv is not None:
            prefix_key, prefix_value = prefix_kv
            for x in (prefix_key, prefix_value):
                _check_nhd(x, device)
                if x.shape != prefix_query.shape:
                    raise ValueError("Incompatible prefix tensors")
        self.n = n = key.size(1) + (p if prefix_kv is not None else 0)
        if (
            not 1 <= p <= 64
            or not 8192 < n <= 1048576
            or n * h * 128 >= 2**31
            or query.size(1) + p != n
            or prefix_query.size(2) != h
            or query.size(2) != h
        ):
            raise ValueError("Expected complementary prefix and body queries")
        self.native = kernels(device)
        if self.native is None:
            raise RuntimeError("Missing dense FP4 image")
        stream = torch.cuda.current_stream(device).cuda_stream
        self.mode, trials, params = _plan(n, "prefix")
        if leading_scores:
            # The first 64 QK scores bypass the FP4 dot product. Give the
            # main bank almost all of the calibration sample in this case.
            params.update(pre=16, qp=4)
        self.v = torch.empty((h, (n + 63) // 64, 4608), device=device, dtype=torch.uint8)
        self.k = torch.empty_like(self.v)
        sq, sk, mean, qs, ks = prepare.moments(
            query,
            key,
            p,
            self.v,
            _signs(device),
            _rotation(device),
            prefix_query=prefix_query,
            prefix_key=prefix_key,
            **params,
        )
        if leading_scores:
            self.mean = mean
        self.signs = qs
        self.spread = sq.clone()
        self.anchor = value.new_empty((h, 128))
        if prefix_kv is None:
            self.native.pack(key, mean, ks, sk, self.k, self.mode, "Direct", 0, stream)
            prepare._center[(h, 8)](value, self.anchor, p, n, h, 1024, 1.0, num_warps=4)
            self.native.encode(value, self.v, self.anchor, trials, 0.20, "Direct", 0, stream)
            self.first = value[:, :64].clone()
        else:
            pack, encode = _prefix_pack(device, self.mode)
            rows = Struct("=i").pack(p)
            blocks = (n + 63) // 64
            pack(
                blocks,
                h,
                stream,
                _PACK.pack(
                    key.data_ptr(),
                    mean.data_ptr(),
                    ks.data_ptr(),
                    sk.data_ptr(),
                    self.k.data_ptr(),
                    n,
                    h,
                    self.k.stride(0),
                    1.0 / 6,
                    prefix_key.data_ptr(),
                )
                + rows,
            )
            torch.autograd.graph.increment_version(self.k)
            prepare._center[(h, 8)](value, self.anchor, 0, n - p, h, 1024, 1.0, num_warps=4)
            encode(
                blocks,
                h,
                stream,
                _VALUE.pack(
                    value.data_ptr(),
                    self.v.data_ptr(),
                    self.anchor.data_ptr(),
                    n,
                    h,
                    blocks,
                    0.20,
                    prefix_value.data_ptr(),
                )
                + rows,
            )
            torch.autograd.graph.increment_version(self.v)
            self.first = torch.cat((prefix_value, value[:, : 64 - p]), dim=1)

    def attend_(self, query):
        _check_nhd(query, self.k.device)
        h, n, t = self.heads, self.n, query.size(1)
        if query.size(2) != h or t > 1048576 or torch.is_grad_enabled():
            raise ValueError("Incompatible prefix cache")
        stream = torch.cuda.current_stream(query.device).cuda_stream
        nq = (t + 127) // 128
        packed = torch.empty((h, nq * 8, 1152), dtype=torch.uint8, device=query.device)
        self.native.pack(query, None, self.signs, self.spread, packed, self.mode, "Direct", 0, stream)
        query[0, ::192].copy_(self.anchor)
        args = _DENSE.pack(
            packed.data_ptr(),
            self.k.data_ptr(),
            self.v.data_ptr(),
            self.first.data_ptr(),
            query.data_ptr(),
            t,
            n,
            h,
            nq,
            (n + 63) // 64,
            0,
            0.0,
            0.272,
            1.0,
            1.58,
            52.0,
            6.8,
        )
        self.native.core("prefix")((t + 191) // 192, h, stream, args)
        torch.autograd.graph.increment_version(query)
        return query


@lru_cache(None)
def _wave(device, name, shared):
    mod = _image(device, "sage3/waves")
    if mod is None:
        raise RuntimeError("Missing Sage3 wave kernels")
    return _Launch(mod, name, 256, _DENSE.size, shared)


def dense_wave(native, name, q, k, v, original, out, anchor, ratio, stream, split, tail_tiles):
    """Split only the final wave. Each new CTA gets its own V anchor
    before any CTA can overwrite the output holding the original one.
    """
    _, n, h, _ = out.shape
    wide = name.startswith("wide")
    joint = name.startswith(("small", "shared", "split", "joint"))
    stride = 128 if wide else 192
    heads = h // 2 if wide else h
    tiles = (n + stride - 1) // stride
    main = max(4 if joint else 1, tiles - tail_tiles)
    first = main * stride
    if first >= n:
        return native.attention(name, q, k, v, original, out, ratio, stream, split)
    child = name + "_v" if split else name
    wave = _wave(q.device, child, native.core(child).shared)
    if name in ("shared", "small_shared"):
        out[0, first::64].copy_(anchor)

    def payload(start):
        return _DENSE.pack(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            original.data_ptr(),
            out.data_ptr(),
            n,
            n,
            h,
            (n + 127) // 128,
            (n + 63) // 64,
            start,
            0.0,
            ratio,
            1.0,
            1.58,
            52.0,
            6.8,
        )

    if split:
        native.core(name + "_p")(3, h, stream, payload(0))
        native.core(child)(main - 3, h, stream, payload(0))
    else:
        native.core(name)(main, heads, stream, payload(0))
    wave((n - first + 63) // 64, heads, stream, payload(first // 64))
    torch.autograd.graph.increment_version(out)


def dense(q, k, v, conditioning=("image", 0), *, tail_tiles=1):
    """Explicit comparison of the dense 64-row final wave with the original."""
    from .attention import run
    from ..fast import can_use_dense_fp4

    if not isinstance(tail_tiles, int) or tail_tiles < 0 or not can_use_dense_fp4(q, k, v, conditioning):
        raise ValueError("Unsupported dense FP4 wave configuration")
    return run(
        kernels(q.device), q, k, v, None, *conditioning, _signs(q.device), _rotation(q.device), tail_tiles=tail_tiles
    )


def repeated_attention(q, k, v, lengths, *, recycle_q=False):
    """Short repeated banks with a guaranteed identical projected K and V suffix."""
    _check_shapes(q, k, v)
    _length(lengths, q.device)
    n, h, keys = q.size(1), q.size(2), k.size(1)
    if keys > 4096 or q.numel() >= 2**31 or (recycle_q and any(torch._C._overlaps(q, x) for x in (k, v))):
        raise ValueError("Invalid repeated attention input")
    out = q if recycle_q else torch.empty_like(q)
    prepare._repeated[((n+63)//64, h)](q, k, v, lengths, out, n, keys, h, h//k.size(2), k.stride(1),
                                      64, 64, num_warps=4, num_stages=2)
    torch.autograd.graph.increment_version(out)
    return out
