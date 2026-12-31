// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
struct alignas(128) PairBuf {
    uint8_t k[2 * BLOCK_BYTES];
    uint8_t v[2 * BLOCK_BYTES];
};

template<int CWARPS, int STAGES>
struct alignas(128) WsDenseScratch {
    PairBuf pair[STAGES];
    __nv_bfloat162 bias[64];
#if GROUPED
#if COMPACT
    float4 scale;
#endif
#endif
    uint64_t mbar_full[STAGES];
    uint64_t mbar_empty[STAGES];
};

#if GROUPED
template<int CWARPS, int STAGES, int CREGS>
#else
template<int CWARPS, int STAGES, int CREGS, int Region>
#endif
__device__ __forceinline__ void full4_dense_core(DenseArgs args) {
    extern __shared__ __align__(128) uint8_t workspace[];
    auto &s = *reinterpret_cast<WsDenseScratch<CWARPS, STAGES>*>(workspace);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if GROUPED
    const int qm = blockIdx.x, h = blockIdx.y;
#else
    constexpr bool First=Region==1;
    const int qm = blockIdx.x + (Region==2 ? 3 : 0), h = blockIdx.y;
#endif

    if (threadIdx.x < 64) {
        size_t row=(size_t(qm)*CWARPS*16*args.h+h);
#if GROUPED
        s.bias[threadIdx.x]=reinterpret_cast<__nv_bfloat162*>(args.out)[row*64+threadIdx.x];
#else
#if STORAGE==2
        auto anchor=args.out+(First ? 576*args.h+h : row)*128;
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(anchor)[threadIdx.x];
#elif STORAGE==1
        auto anchor=args.q+(size_t(h+1)*args.nq*8)*Q16_BYTES-Q16_BYTES+576;
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(anchor)[threadIdx.x+16*(threadIdx.x/16)];
#else
        auto anchor=args.q+(size_t(h+1)*args.nq*8)*Q16_BYTES-256;
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(anchor)[threadIdx.x];
#endif
#endif
    }
    if (threadIdx.x == 0) {
#if GROUPED
#if COMPACT
        size_t row=(size_t(qm)*CWARPS*16+1)*args.h+h;
        s.scale=*reinterpret_cast<const float4*>(args.out+row*128+120);
#endif
#endif
#pragma unroll
        for (int i = 0; i < STAGES; i++) {
            mbar_init(&s.mbar_full[i], 1);
            mbar_init(&s.mbar_empty[i], CWARPS);
        }
    }
    __syncthreads();

    const int n_chunks = (args.nb + 63) / 64;
    const int c_diag = min((qm * CWARPS * 16) / 4096, n_chunks - 1);

    if (warp >= CWARPS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (warp == CWARPS && lane == 0) {
            const uint8_t *k_head = args.k + size_t(h) * args.nb * BLOCK_BYTES;
            const uint8_t *v_head = args.v + size_t(h) * args.nb * BLOCK_BYTES;


            int p_slot = 0, p_issued = 0;
            uint32_t p_ephase = 0;

            for (int ci = 0; ci < n_chunks; ci++) {
                const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
                const int blk_start = cblk * 64;
                const int blk_count = min(64, args.nb - blk_start);

                for (int local = 0; local < blk_count; local += 2) {
                    if (p_issued >= STAGES) {
                        mbar_wait(&s.mbar_empty[p_slot], p_ephase);
                        p_ephase ^= int(p_slot==STAGES-1);
                    }
                    int blk_abs = blk_start + local;
                    uint32_t nb_here = (local + 1 < blk_count) ? (2 * BLOCK_BYTES) : BLOCK_BYTES;
                    mbar_expect_tx(&s.mbar_full[p_slot], 2 * nb_here);
                    tma_bulk_1d(s.pair[p_slot].k, k_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    tma_bulk_1d(s.pair[p_slot].v, v_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    p_slot = (p_slot + 1 == STAGES) ? 0 : (p_slot + 1);
                    p_issued++;
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREGS));
    const int w_glob = qm * CWARPS + warp;
    const bool valid_w = (w_glob * 16) < args.tq;
    RowTile q = valid_w ? load_rows(args.q + (size_t(h) * (args.nq * 8) + w_glob) * Q16_BYTES, lane) : RowTile{};
    Output sum = {};
#if GROUPED
#if COMPACT
    const float* scale=reinterpret_cast<const float*>(&s.scale);
#else
    const float* scale=reinterpret_cast<const float*>(args.q + size_t(h+1)*args.nq*8*Q16_BYTES-16);
#endif
    args.sl=scale[0]; args.slope=scale[1]; args.center=scale[2];
#endif

    int c_slot = 0;
    uint32_t c_fphase = 0;
    const int tail_rem = args.tk & 63;
#if !(GROUPED)

    // The first CTAs traverse the prefix first. Only the denominator is needed for
    // those 512 keys. The local normalized mean is already in these output rows.
    const bool refine=Region==0 ? qm<int(args.init) : First;
    if(refine){
        sum.base[0]=sum.base[1]=4.0f;
                for (int local = 0; local < 8; local += 2) {
            mbar_wait(&s.mbar_full[c_slot], c_fphase);
            c_fphase ^= int(c_slot==STAGES-1);
            const PairBuf &pb = s.pair[c_slot];
            uint32_t sm0 = 0u;
            uint32_t sm1 = 0u;
            consume_k64_dense<false,true>(pb.k, pb.v, q, sum, sm0, 64, lane,args);
            consume_k64_dense<false,true>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, sm1, 64, lane,args);
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }

#pragma unroll
        for(int r=0;r<2;r++) {
            int row=w_glob*16+r*8+(lane>>2);
            auto y=reinterpret_cast<const __nv_bfloat162*>(args.out+(size_t(row)*args.h+h)*128);
#pragma unroll
            for(int j=0;j<16;j++) {
                int idx=j*4+(lane&3);
                float2 bias=__bfloat1622float2(s.bias[idx]);
                float2 a=__bfloat1622float2(y[idx]);
                sum.o[j][2*r]=(a.x-bias.x)*sum.l[2*r];
                sum.o[j][2*r+1]=(a.y-bias.y)*sum.l[2*r];
            }
        }
    }

#endif

#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ci++) {
        const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
        const int blk_start = cblk * 64;
        const int blk_count = min(64, args.nb - blk_start);

#if GROUPED
        if (ci == 0) sum.base[0] = sum.base[1] = 0.f;
#else
        if (ci == 0 && !refine) sum.base[0] = sum.base[1] = 4.0f;
#endif
        const bool is_last_chunk = (blk_start + blk_count == args.nb);
        const int fast_end = (is_last_chunk && (tail_rem != 0 || (blk_count & 1)))
                                 ? ((blk_count - 1) & ~1)
                                 : blk_count;
#pragma unroll 1
#if GROUPED
        for (int local = 0; local < fast_end; local += 2) {
#else
        for (int local = (refine && ci==0) ? 8 : 0; local < fast_end; local += 2) {
#endif
            mbar_wait(&s.mbar_full[c_slot], c_fphase);
            c_fphase ^= int(c_slot==STAGES-1);
            const PairBuf &pb = s.pair[c_slot];
            uint32_t sm0 = 0u;
            uint32_t sm1 = 0u;
            consume_k64_dense<false>(pb.k, pb.v, q, sum, sm0, 64, lane,args);
            consume_k64_dense<false>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, sm1, 64, lane,args);
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }
        if (__builtin_expect(fast_end < blk_count, 0)) {
            int local = fast_end;
            mbar_wait(&s.mbar_full[c_slot], c_fphase);
            c_fphase ^= int(c_slot==STAGES-1);
            const PairBuf &pb = s.pair[c_slot];
            int blk0 = blk_start + local;
            int tv0 = (blk0 == args.nb - 1 && tail_rem) ? tail_rem : 64;
            consume_k64_dense<true>(pb.k, pb.v, q, sum, 0u, tv0, lane,args);
            if (local + 1 < blk_count) {
                int blk1 = blk0 + 1;
                int tv1 = (blk1 == args.nb - 1 && tail_rem) ? tail_rem : 64;
                consume_k64_dense<true>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, 0u, tv1, lane,args);
            }
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }
    }

    if (valid_w) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int row = w_glob * 16 + r * 8 + (lane >> 2);
            if (row < args.tq) {
                float l = sum.l[2 * r];
                float inv = l > 1.e-20f ? __frcp_rn(l) : 0.f;
                BF *o = args.out + (size_t(row) * args.h + h) * 128;
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    float2 bias=__bfloat1622float2(s.bias[j*4+(lane&3)]);
                    reinterpret_cast<__nv_bfloat162*>(o)[j * 4 + (lane & 3)] =
                        __floats2bfloat162_rn(fmaf(sum.o[j][2*r],inv,bias.x), fmaf(sum.o[j][2*r+1],inv,bias.y));
                }
            }
        }
    }
}
