// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
#if WIDE
template<bool CheckTail>
#else
template<bool CheckTail,bool Mass=false>
#endif
__device__ __forceinline__ void consume_k64_dense(
#if WIDE
    const uint8_t *smem_k, const uint8_t *smem_v, const RowTile *q, Output &sum, Output &other,
#else
    const uint8_t *smem_k, const uint8_t *smem_v, const RowTile &q, Output &sum,
#endif
    uint32_t smooth_packed, int tail_valid, int lane, const DenseArgs &args) {
    float d[8][4] = {};
#if WIDE
    scores64(d, q[0], smem_k, lane);
    scores64(d, q[1], smem_k + 2 * BLOCK_BYTES, lane);
#else
    scores64(d, q, smem_k, lane);
#endif
    if constexpr (CheckTail) {
        if (tail_valid < 64) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int token = permute(i * 8 + (lane & 3) * 2);
                if (token >= tail_valid) d[i][0] = d[i][2] = -INFINITY;
                if (token + 1 >= tail_valid) d[i][1] = d[i][3] = -INFINITY;
            }
        }
    }
#if WIDE
    constexpr float p_sl=0.7071067811865475f;
    const float p_slope=args.slope, p_center=args.center;
#elif EDGE
    constexpr float p_sl=1.f, p_slope=1.65f, p_center=7.f;
#elif GROUPED
    constexpr float p_sl=1.f;
    const float p_slope=args.slope, p_center=args.center;
#else
    constexpr float p_sl=.995f, p_slope=1.6f, p_center=SHORT ? 6.85f : 6.91f;
#endif
    constexpr float p_offset=52.f;
    constexpr float2 smooth = {0.f,0.f};
    float m_raw[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int rr = 2 * r;
            float m01 = fmaxf(fmaxf(d[i*4+0][rr], d[i*4+0][rr+1]), fmaxf(d[i*4+1][rr], d[i*4+1][rr+1]));
            float m23 = fmaxf(fmaxf(d[i*4+2][rr], d[i*4+2][rr+1]), fmaxf(d[i*4+3][rr], d[i*4+3][rr+1]));
            m_raw[i][r] = fmaxf(m01, m23);
        }
    }
    float m0 = fmaf(fmaxf(m_raw[0][0], m_raw[1][0]), (SL2*p_sl), smooth.x);
    float m1 = fmaf(fmaxf(m_raw[0][1], m_raw[1][1]), (SL2*p_sl), smooth.y);
    if (__builtin_expect(__any_sync(ACTIVE, m0 - sum.base[0] > 12.f || m1 - sum.base[1] > 12.f), 0)) {
        m0 = fmaxf(m0, __shfl_xor_sync(ACTIVE, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(ACTIVE, m1, 2));
        rebase(sum, max_pair(m0), max_pair(m1));
#if WIDE
        rebase(other, max_pair(m0), max_pair(m1));
#endif
    }
    const float off0 = smooth.x - sum.base[0];
    const float off1 = smooth.y - sum.base[1];
    const float SL2_32=SL2*p_sl*0.03125f;
    const float toff0 = fmaf(off0, 0.03125f, (49152.f+p_offset / 256.f));
    const float toff1 = fmaf(off1, 0.03125f, (49152.f+p_offset / 256.f));
    const float bb0 = fmaf(off0, p_slope / 512.f, (p_center+p_slope*((p_offset-0.5f)*0.125f))/512.f);
    const float bb1 = fmaf(off1, p_slope / 512.f, (p_center+p_slope*((p_offset-0.5f)*0.125f))/512.f);
    Probability p;
    float units[4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float grid = __fmaf_rd(max_pair(m_raw[i][r]), SL2_32, r ? toff1 : toff0);

            int c = max(0x47400008, __float_as_int(grid));
            units[2 * i + r] = __uint_as_float((uint32_t(c) << 20) + (928u << 20));
            float shift = __saturatef(grid - 49152.f);
            float b = fmaf(-p_slope/16.f, shift, r ? bb1 : bb0);
            p.a[2 * i + r] = encode_prob(d + 4 * i, r * 2, b, SL2*p_sl*(p_slope/512.f));
        }
    }
    unsigned a = scales4(units[0], units[1], units[2], units[3]);
    unsigned b = __shfl_xor_sync(ACTIVE, a, 2);
    p.sf = __byte_perm(a, b, (lane & 1) ? 0x7351 : 0x6240);
#if WIDE
    accumulate(sum, p, smem_v, lane);
    accumulate(other, p, smem_v + 2*BLOCK_BYTES, lane);
#else
    if constexpr(Mass) {
        mma4(sum.l,p.a[0],p.a[1],p.a[2],p.a[3],0x22222222u,0x22222222u,p.sf,0x38383838u);
    } else accumulate(sum, p, smem_v, lane);
#endif
}
