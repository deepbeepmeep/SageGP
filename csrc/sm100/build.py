# Copyright 2026 DeepBeepMeep, Apache-2.0. Based on SageAttention 2's
# buffered FP8 algorithm, Copyright (c) 2024 by SageAttention team.
"""Compile SM100/103 native Tensor Core attention offline with Triton 3.6."""
import argparse
import json
from pathlib import Path
import shutil

import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
import triton.language as tl


@triton.jit
def sagegp_fp8(Q, K, V, O, QS, KS, VS, LENGTH, LSE,
               T, N, H, HK, STORED, MODE, WRITE_LSE, SCALE_BITS,
               BQ, TQ, HQ, BK, TK, HKV, BV, DV, HV, BO, TO, HO, D: tl.constexpr):
    # Each CTA owns 128 rows, as in Sage2's dense per-warp quantizer.
    # MODE 0 dense, 1 lengths, 2 repeated, 3 causal, 4 staged boolean prefix.
    h, b = tl.program_id(1), tl.program_id(2)
    r = tl.program_id(0) * 128 + tl.arange(0, 128)
    d, j = tl.arange(0, D), tl.arange(0, 64)
    kv = h // (H // HK)
    live = N
    if (MODE == 1) | (MODE == 2):
        live = tl.minimum(N, tl.maximum(0, tl.load(LENGTH + b)))
    if MODE == 4:
        # Consume the projection mask in this launch, even for an empty row.
        mask = LENGTH.to(tl.pointer_type(tl.uint8)) + b * N
        if tl.load(mask + N - 1) == 0:
            left, right = 0, N - 1
            while left < right:
                mid = left + (right - left) // 2
                keep = tl.load(mask + mid) != 0
                left = tl.where(keep, mid + 1, left)
                right = tl.where(keep, right, mid)
            live = left
    visible = tl.where((MODE == 1) | (MODE == 4), live, N)
    visible = tl.where(MODE == 3, tl.minimum(N, (tl.program_id(0) + 1) * 128), visible)
    tiles = tl.cdiv(visible, 64)
    body = tl.cdiv(live, 64)
    q = tl.load(Q + b * BQ + h * HQ + r[:, None] * TQ + d[None, :], r[:, None] < T, 0)
    qs = tl.load(QS + (b * H + h) * tl.cdiv(T, 128) * 4 + r // 32)
    base = SCALE_BITS.to(tl.float32, bitcast=True) * 1.44269504
    # V is packed in groups of 16. Gather K in that same order, so each
    # group of four adjacent probabilities is one Sage2 denominator lane.
    order = j // 16 * 16 + j % 4 // 2 * 8 + j % 16 // 4 * 2 + j % 2
    high = tl.full((128,), -5000000., tl.float32)
    den = tl.full((128, 4), 1., tl.float32)
    acc = tl.full((128, D), 0., tl.float32)
    block = 0
    while block < tiles:
        physical = tl.minimum(block, (STORED - 1) // 64)
        key = physical * 64 + order
        k = tl.load(K + b * BK + kv * HKV + key[:, None] * TK + d[None, :], key[:, None] < STORED, 0)
        ks = tl.load(KS + (b * HK + kv) * tl.cdiv(N, 64) + block)
        raw = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        # The last two tiles multiply by the dequant scale before applying
        # the softmax scale. A repeated suffix may straddle that boundary.
        last = block >= tiles - 2
        dequant = qs * ks
        score = tl.where(last, raw * dequant[:, None], raw)
        scale = tl.where(last, base, base * dequant)
        logical = block * 64 + order
        ok = (logical[None, :] < visible) & ((MODE != 3) | (logical[None, :] <= r[:, None]))
        score = tl.where(ok, score, -float('inf'))
        new_high = tl.maximum(high, tl.fma(tl.max(score, 1), scale, -8.807))
        p = tl.exp2(tl.fma(score, scale[:, None], -new_high[:, None]))
        alpha = tl.exp2(high - new_high)
        # Match the four FP32 additions per 16-key fragment in the CUDA core.
        p02, p13 = tl.split(tl.reshape(p, (128, 4, 4, 2, 2)))
        p0, p2 = tl.split(p02)
        p1, p3 = tl.split(p13)
        sums = tl.permute(((p0 + p1) + p2) + p3, (0, 2, 1))
        s02, s13 = tl.split(tl.reshape(sums, (128, 4, 2, 2)))
        s0, s2 = tl.split(s02)
        s1, s3 = tl.split(s13)
        den = ((tl.fma(den, alpha[:, None], s0) + s1) + s2) + s3
        v = tl.load(V + b * BV + kv * HV + d[:, None] * DV + (physical * 64 + j)[None, :])
        # M=128 gives tcgen05.mma on data-center Blackwell. Warp-level
        # mma.sync.e4m3 lowers to FP16 conversion and HMMA on these chips.
        pv = tl.dot(p.to(tl.float8e4nv), tl.trans(v), out_dtype=tl.float16).to(tl.float32)
        acc = tl.fma(acc, alpha[:, None], pv)
        high = new_high
        count = tl.where((MODE == 2) & (block >= body) & (N % 64 == 0),
                         tl.where(last, tiles, tiles - 2) - block, 1)
        for copy in range(1, count):
            den = (((den + s0) + s1) + s2) + s3
            acc += pv
        block += count
    even, odd = tl.split(tl.reshape(den, (128, 2, 2)))
    lo, hi = tl.split(even + odd)
    total = lo + hi
    vs = tl.load(VS + (b * HK + kv) * D + d)
    inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[total],
                                    dtype=tl.float32, is_pure=True, pack=1)
    output = acc * inv[:, None] * vs[None, :]
    tl.store(O + b * BO + h * HO + r[:, None] * TO + d[None, :], tl.where(visible > 0, output, 0.), r[:, None] < T)
    if WRITE_LSE:
        tl.store(LSE + (b * H + h) * T + r, tl.log2(total) + high, r < T)


def build(arch, dim, dtype, output):
    signature = ['*i8', '*i8', '*fp8e4nv', '*' + dtype, '*fp32', '*fp32', '*fp32', '*i32', '*fp32'] + ['i32'] * 20 + ['constexpr']
    assert len(signature) == len(sagegp_fp8.arg_names)
    # The launcher checks 16-byte Q/K/V/O alignment and row strides.
    attrs = {(i,): [['tt.divisibility', 16]] for i in (*range(4), *range(17, 29))}
    src = ASTSource(sagegp_fp8, signature=dict(zip(sagegp_fp8.arg_names, signature)), constexprs={'D': dim}, attrs=attrs)
    k = triton.compile(src, target=GPUTarget('cuda', arch, 32), options={'num_warps': 8, 'num_stages': 1})
    if arch in (100, 103) and 'tcgen05.mma.cta_group::1.kind::f8f6f4' not in k.asm['ptx']:
        raise RuntimeError("The compiler did not select native FP8 Tensor Cores")
    assert k.metadata.global_scratch_size == 0 and k.metadata.profile_scratch_size == 0
    assert k.asm['ptx'].split('.entry sagegp_fp8(')[1].split(')')[0].count('.param') == 31
    name = f'fp8_{dim}_{dtype}_sm{arch}a'
    (output / (name + '.cubin')).write_bytes(k.asm['cubin'])
    print(name, k.metadata.shared, flush=True)
    return name, k.metadata.shared


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', type=int, nargs='+', default=[100, 103])
    parser.add_argument('--ptxas', default=shutil.which('ptxas'))
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[2] / 'sagegp/sm100/cubins')
    args = parser.parse_args()
    if args.ptxas:
        triton.knobs.nvidia.ptxas = args.ptxas
    args.output.mkdir(parents=True, exist_ok=True)
    sizes = dict(build(arch, d, dtype, args.output) for arch in args.arch for d in (64, 128) for dtype in ('fp16', 'bf16'))
    (args.output / 'shared.json').write_text(json.dumps(sizes, indent=2) + '\n', encoding='utf-8')
