# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Dense self-attention on contiguous BF16 NHD projections. Every key contributes."""
import torch

from . import prepare


def _plan(n, layout):
    # The sample rows in Q and K are chosen independently. The 16K band has
    # a tighter packing budget. Wide heads use two 128-channel packers.
    joint = layout == "joint"
    wide = layout == "wide"
    middle = 16384 <= n < 24576
    power = .75
    if n < 9216:
        rows, pre, steps, local = 1024, 208, 12, 9
    elif n < 16384:
        rows, pre, steps, local = 1280, 320, 12, 9
    elif middle:
        rows, pre, steps, local = 1280, 256, 10, 8
    else:
        rows, pre, steps, local = 2048, 384, 14, 10
    qp = 32 if n < 16384 else 64 if middle else 160
    mode = 5 if middle else 6
    trials = 5 if middle and layout in ("video", "image", "joint") else 8 if joint else 6
    gram = n >= 16384
    # The long joint stream needs more video keys and more conditioning
    # queries in its two samples. Keep short streams on their original
    # calibration, including the default feedback damping.
    if joint and n >= 24576:
        pre, qp, power = 128, 192, 1.
    if wide:
        rows, steps, local, mode, trials, gram = 1280, 9, 7, 5, 5, True
    if layout == "suffix":
        qp = 0
    if layout == "prefix":
        pre = 384
    if layout in ("video", "image"):
        qp = 0
        if n >= 24576:
            rows, steps, local, mode = 1536, 12, 9, 5
        if layout == "video" and (-n) % 128 >= 16:
            gram = True
    return mode, trials, dict(pre=pre, count=rows, it=steps, local=local, gram=gram, qp=qp, power=power)


def _group(q, k, storage, pitch):
    prepare._grouped[(q.size(2),)](q, k, storage, q.size(1), q.size(2), pitch,
                                  .36, 1.1, 1.48, 6.68, 1, .06, num_warps=4, num_stages=1)
    torch.autograd.graph.increment_version(storage)


def _pack(native, q, k, layout, prefix, order, mode, params, signs, rotation, stream, *, return_mean=False):
    _, n, h, _ = q.shape
    nq = (n+127)//128*8
    nk = (n+63)//64
    wide = layout == "wide"
    if wide or (layout == "joint" and params["gram"]):
        sizes = (h*nq*1152, h*nk*4608, h*nk*4608)
        storage = torch.empty(sum(sizes), device=q.device, dtype=torch.uint8)
        x, y, v = storage.split(sizes)
        x, y, v = x.view(h,nq,1152), y.view(h,nk,4608), v.view(h,nk,4608)
    else:
        v = torch.empty((h,nk,4608), device=q.device, dtype=torch.uint8)
        x = None
        y = torch.empty_like(v) if order == "Mixed" else None
    # Wide heads use 1280 calibration rows even at 8193 tokens, where
    # their ordinary V allocation is slightly smaller than both samples.
    need = h*params["count"]*512
    samples = v if v.numel() >= need else v.new_empty(need)
    sq, sk, mean, qs, ks = prepare.moments(q, k, prefix, samples, signs, rotation,
                                           workspace=y if params["gram"] else None, **params)
    if x is None:
        x = torch.empty((h,nq,1152), device=q.device, dtype=torch.uint8)
    native.pack(q, None, qs, sq, x, mode, "Direct", 0, stream)
    if (-n)%128 >= 16:
        # Metadata lives in a completely unused 16-row query record.
        pitch = x.stride(0)//4
        if wide:
            prepare._wide[(h//2,)](q, k, x.view(torch.float32), n, h//2, pitch,
                                    .36, 1.1, 1.48, 6.68, .275, num_warps=4, num_stages=1)
            torch.autograd.graph.increment_version(x)
        elif order == "Mixed":
            prepare._layout[(h,)](q, k, x.view(torch.float32), n, h, pitch,
                                  1., 1, -11, .33, .95, 1.48, 6.68, .04, num_warps=4, num_stages=1)
            torch.autograd.graph.increment_version(x)
        elif order == "Stripe":
            _group(q, k, x.view(torch.float32), pitch)
    if y is None:
        y = torch.empty_like(v)
    key_order = "Long" if n >= 24576 and order == "Mixed" else order
    native.pack(k, mean, ks, sk, y, mode, key_order, x.data_ptr(), stream)
    return (x, y, v, mean) if return_mean else (x, y, v)


def _joint(out, q4, pad):
    # The first three CTAs need a separate value anchor while their output
    # rows hold the high precision local result. Other CTAs own their rows.
    n, h = out.shape[1:3]
    mean = out[0,576]
    name = "small" if 9216 <= n < 16384 else "joint"
    if pad < 4:
        out[0,768::192].copy_(mean)
        return ("small_shared" if name == "small" else "shared"), True
    if pad < 16:
        dst = q4.view(h,-1)[:,-640:-128].view(torch.bfloat16)
        dst.view(h,4,64)[:,:,32:].copy_(mean.view(h,4,32))
        name = "small_split" if name == "small" else "split"
    else:
        q4.view(h,-1)[:,-256:].view(torch.bfloat16).copy_(mean)
    return name, n >= 16384


def run(native, query, key, value, out, layout, conditioning, signs, rotation, *, tail_tiles=0):
    _, n, heads, width = query.shape
    wide = width == 256
    h = heads * (2 if wide else 1)
    q, k, v = (t.view(1,n,h,128) for t in (query, key, value))
    stream = torch.cuda.current_stream(q.device).cuda_stream
    pad = (-n)%128
    prefix = 0 if layout == "suffix" else conditioning
    order = "Direct"
    if layout == "suffix":
        order = "Suffix128" if conditioning > 64 else "Suffix64"
    elif layout in ("video", "image"):
        order = "Mixed" if layout == "video" and pad >= 16 else "Stripe"
    mode, trials, params = _plan(n, layout)
    q4, k4, v4 = _pack(native, q, k, layout, prefix, order, mode, params, signs, rotation, stream)
    if out is None:
        out = torch.empty_like(query)
    dst = out.view(1,n,h,128)
    fraction = .75 if layout in ("joint", "image", "video") else 1.
    weight = .20 if layout in ("prefix", "suffix") else .05
    # Recycled Q must retain its first 576 rows until the local correction.
    anchor = dst[0,576 if layout == "joint" else 0]
    if layout in ("video", "image") and pad < 16:
        _group(q, k, dst[0,1].view(torch.float32), 64)
    prepare._center[(h,8)](v, anchor, prefix, n, h, 1024, fraction, num_warps=4)
    torch.autograd.graph.increment_version(dst)
    split = False
    if layout == "joint":
        name, split = _joint(dst, q4, pad)
    else:
        stride = 64 if tail_tiles else (128 if wide else 192)
        dst[0,stride::stride].copy_(dst[0,0])
        if wide:
            name = "wide" if pad >= 16 else "wide_tail"
        elif layout in ("video", "image"):
            name = "visual" if pad >= 16 else "visual_tail"
        else:
            name = "suffix128" if order == "Suffix128" else layout
    native.encode(v, v4, anchor, trials, weight, order, q4.data_ptr(), stream)
    if layout == "joint":
        prepare.local(q, k, v, dst, 3, (64,64,4,3))
    elif name == "visual_tail":
        # With <16 spare Q rows each 192-row tile has a second output row.
        dst[0,1+stride::stride,:,120:].copy_(dst[0,1,:,120:])
    ratio = 3. if layout == "joint" else .275 if wide else .272
    if tail_tiles:
        from .layouts import dense_wave
        dense_wave(native, name, q4, k4, v4, v, dst, anchor, ratio, stream, split, tail_tiles)
    else:
        native.attention(name, q4, k4, v4, v, dst, ratio, stream, split)
    return out
