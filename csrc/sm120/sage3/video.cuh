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

#ifdef SAGE3_ROWS
template<int CWARPS, int STAGES, int CREGS, SinkMode Mode=SinkMode::full>
__device__ __forceinline__ void full4_dense_core(DenseArgs args, int *votes=nullptr) {
    constexpr bool probe = Mode == SinkMode::probe;
    constexpr bool select = Mode == SinkMode::select;
    constexpr bool mixed = Mode == SinkMode::mixed;
    constexpr bool Partial = select || mixed;
    constexpr bool repair = Mode == SinkMode::repair;
#ifdef SAGE3_LENGTHS
    // Static allocation pitch, replay-time key count. The probe never
    // writes output and the repair grid is indexed by buckets, not heads.
    const int pitch = args.nb;
    args.tk = min(args.tk, max(0, *args.length));
    if (!args.tk) {
        if constexpr (!probe && !repair) {
            for (int i=threadIdx.x; i<CWARPS*16*16; i+=blockDim.x) {
                int row = (blockIdx.x + (CWARPS < 12 ? args.selective : 0))*CWARPS*16 + i/16;
                if (row<args.tq)
                    reinterpret_cast<uint4*>(args.out)[(size_t(row)*args.h+blockIdx.y)*16+(i&15)] = {};
            }
        }
        return;
    }
    args.nb = (args.tk+63)/64;
#endif
#else
#if GROUPED
template<int CWARPS, int STAGES, int CREGS>
#else
template<int CWARPS, int STAGES, int CREGS, int Region>
#endif
__device__ __forceinline__ void full4_dense_core(DenseArgs args) {
    constexpr bool Partial = false;
#endif
    extern __shared__ __align__(128) uint8_t workspace[];
    auto &s = *reinterpret_cast<WsDenseScratch<CWARPS, STAGES>*>(workspace);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#ifdef SAGE3_ROWS
    const int tiles = (args.tq + CWARPS*16 - 1) / (CWARPS*16);
#ifdef SAGE3_LAYOUT
#ifdef SAGE3_PARTS
    const int qm = blockIdx.x / args.splits + args.first_tile;
#else
    const int qm = blockIdx.x + args.first_tile;
#endif
    // Keep the 192-row parent tile's diagonal even in a 64-row last wave.
    const int parent = (qm * CWARPS) / 12;
    args.row_base = (qm * CWARPS + warp) * 16;
#elif defined(SAGE3_LENGTHS)
    // Only the child grids borrow the unused selector for their starting tile.
    const int qm = probe ? (2*blockIdx.x+1)*tiles / (2*gridDim.x)
                         : blockIdx.x + (CWARPS < 12 ? args.selective : 0);
    const int parent = qm * CWARPS / 12;
#elif defined(SAGE3_GROUPED_TAIL)
    // A 64-row grid starts at a parent boundary. 128-row grids only
    // cover one diagonal band, so both child sizes retain key order.
    const int qm = blockIdx.x + args.selective;
    const int parent = qm * CWARPS / 12;
#else
    const int qm = probe ? (2*blockIdx.x+1)*tiles / (2*gridDim.x) : blockIdx.x;
    const int parent = qm;
#endif
    const int h = blockIdx.y;
    const int bands = ((args.first % CHUNK) + (tiles-1)*TILE) / CHUNK + 1;
    const int band = repair ? h % bands : ((args.first % CHUNK) + parent*TILE) / CHUNK;
    const int kv = repair ? h / bands : h / args.ratio;
    int row0 = -1, row1 = -1;
    if constexpr (repair) {
        Bucket bucket(args, votes, kv, band);
        int n = *bucket.count;
        if (qm*TILE >= n) return;
        int pos = qm*TILE + warp*16 + (lane>>2);
        if (pos < n) row0 = bucket.rows[pos];
        if (pos+8 < n) row1 = bucket.rows[pos+8];
    }
#elif defined(SAGE3_WAVE)
#if !GROUPED
    constexpr bool First=false;
#endif
    const int qm = blockIdx.x + args.padded, h = blockIdx.y;
#elif GROUPED
    const int qm = blockIdx.x, h = blockIdx.y;
#else
    constexpr bool First=Region==1;
    const int qm = blockIdx.x + (Region==2 ? 3 : 0), h = blockIdx.y;
#endif

    if (threadIdx.x < 64) {
#if !defined(SAGE3_ROWS) && (GROUPED || STORAGE == 2)
        size_t row=(size_t(qm)*CWARPS*16*args.h+h);
#endif
#ifdef SAGE3_ROWS
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(args.anchor)[kv*64+threadIdx.x];
#elif GROUPED
        s.bias[threadIdx.x]=reinterpret_cast<__nv_bfloat162*>(args.out)[row*64+threadIdx.x];
#else
#ifdef SAGE3_BUCKET
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(args.kc)[h*64+threadIdx.x];
#elif STORAGE==2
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
#ifdef SAGE3_DIRECT
            // Only consumers with live queries arrive at each empty barrier.
            mbar_init(&s.mbar_empty[i], min(CWARPS, (args.tq+15)/16-qm*CWARPS));
#else
            mbar_init(&s.mbar_empty[i], CWARPS);
#endif
        }
    }
    __syncthreads();

    const int n_chunks = (args.nb + 63) / 64;
#ifdef SAGE3_ROWS
    // A compacted row retains its original diagonal-first visit order.
    const int c_diag = min(args.first / CHUNK + band, n_chunks - 1);
#else
    // The split CTAs must start on the same diagonal as their parent.
    const int c_diag = min((qm * CWARPS / 12 * 192) / 4096, n_chunks - 1);
#endif
#ifdef SAGE3_ROWS
    const int visits = probe ? 1 : n_chunks;
#else
    const int visits = n_chunks;
#endif
    if (warp >= CWARPS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (warp == CWARPS && lane == 0) {
#ifdef SAGE3_ROWS
#ifdef SAGE3_LAYOUT
            const size_t head_offset = size_t(kv) * args.pitch * BLOCK_BYTES;
#elif defined(SAGE3_LENGTHS)
            const size_t head_offset = size_t(kv) * pitch * BLOCK_BYTES;
#else
            const size_t head_offset = size_t(kv) * args.nb * BLOCK_BYTES;
#endif
#else
#ifdef SAGE3_BUCKET
            const size_t head_offset = size_t(h) * args.padded * BLOCK_BYTES;
#else
            const size_t head_offset = size_t(h) * args.nb * BLOCK_BYTES;
#endif
#endif
            const uint8_t *k_head = args.k + head_offset;
            const uint8_t *v_head = args.v + head_offset;


            int p_slot = 0, p_issued = 0;
            uint32_t p_ephase = 0;

            for (int ci = 0; ci < visits; ci++) {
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
#ifdef SAGE3_LAYOUT
                    // A complete repeated tile has the same codes at every position.
                    // Keep the multiplicity and original MMA accumulation order.
                    if (args.repeated && blk_abs >= args.repeated-1) {
                        for (int j=0; j<(nb_here==BLOCK_BYTES ? 1 : 2); ++j) {
                            size_t pos = size_t(args.repeated-1)*BLOCK_BYTES;
                            tma_bulk_1d(s.pair[p_slot].k+j*BLOCK_BYTES,k_head+pos,BLOCK_BYTES,&s.mbar_full[p_slot]);
                            tma_bulk_1d(s.pair[p_slot].v+j*BLOCK_BYTES,v_head+pos,BLOCK_BYTES,&s.mbar_full[p_slot]);
                        }
                    } else
#endif
                    {
                        tma_bulk_1d(s.pair[p_slot].k, k_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                        tma_bulk_1d(s.pair[p_slot].v, v_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    }
                    p_slot = (p_slot + 1 == STAGES) ? 0 : (p_slot + 1);
                    p_issued++;
                }
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(CREGS));
    const int w_glob = qm * CWARPS + warp;
#ifdef SAGE3_DIRECT
    if (w_glob * 16 >= args.tq) return;
#endif
#ifdef SAGE3_ROWS
    const bool valid_w = repair || (w_glob * 16) < args.tq;
    RowTile q = repair ? gather_rows(args, row0, row1, lane) :
#else
    const bool valid_w = (w_glob * 16) < args.tq;
    RowTile q =
#endif
        valid_w ? load_rows(args.q + (size_t(h) * (args.nq * 8) + w_glob) * Q16_BYTES, lane) : RowTile{};
    Output sum = {};
#if GROUPED && !defined(SAGE3_ROWS)
#if COMPACT
    const float* scale=reinterpret_cast<const float*>(&s.scale);
#else
    const float* scale=reinterpret_cast<const float*>(args.q + size_t(h+1)*args.nq*8*Q16_BYTES-16);
#endif
    args.sl=scale[0]; args.slope=scale[1]; args.center=scale[2];
#endif

#ifdef SAGE3_ROWS
    // With selective or mixed sinks, skipping the full sum still requires
    // a lower bound and a rounding check. It never asserts the gate is one.
    bool skip_full = select || Mode == SinkMode::absent;
    if constexpr (mixed) {
        // The entire CTA starts on one path. A warp with a proven unit
        // gate can also stop accumulating the full denominator below.
        // Four pilot tiles per head, with risk in units of 1/256 per row.
        // Reserve some of the launch-wide replay budget for outliers.
        skip_full = head_risk(args, votes)[h] <= 4*TILE*16;
    }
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
    for (int ci = 0; ci < visits; ci++) {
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
#ifdef SAGE3_ROWS
        // Specialize the whole loop. There is no sink branch per key pair.
        auto pairs = [&](auto tag) {
            constexpr bool Skip = decltype(tag)::value;
#else
        constexpr bool Skip = false;
#endif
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
#ifdef SAGE3_LAYOUT
                sm0 = (blk_start+local)*64;
                sm1 = sm0+64;
#endif
                consume_k64_dense<false,Skip,Partial && Skip>(pb.k, pb.v, q, sum, sm0, 64, lane,args);
                consume_k64_dense<false,Skip,Partial && Skip>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, sm1, 64, lane,args);
                if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
                c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
            }
#ifdef SAGE3_ROWS
        };
        if (skip_full) pairs(std::true_type{});
        else pairs(std::false_type{});
#endif
        if (__builtin_expect(fast_end < blk_count, 0)) {
            int local = fast_end;
            mbar_wait(&s.mbar_full[c_slot], c_fphase);
            c_fphase ^= int(c_slot==STAGES-1);
            const PairBuf &pb = s.pair[c_slot];
            // The final partial key tile can also be the first tile visited.
            // Keep the same per-warp choice across it and the steady loop.
            int blk0 = blk_start + local;
            int tv0 = (blk0 == args.nb - 1 && tail_rem) ? tail_rem : 64;
#ifdef SAGE3_ROWS
            auto tail = [&](auto tag) {
                constexpr bool SkipTailSink = decltype(tag)::value;
#else
                constexpr bool SkipTailSink = false;
#endif
                consume_k64_dense<true,SkipTailSink,Partial && SkipTailSink>(
                    pb.k, pb.v, q, sum, blk0*64, tv0, lane,args);
                if (local + 1 < blk_count) {
                    int blk1 = blk0 + 1;
                    int tv1 = (blk1 == args.nb - 1 && tail_rem) ? tail_rem : 64;
                    consume_k64_dense<true,SkipTailSink,Partial && SkipTailSink>(
                        pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, blk1*64, tv1, lane,args);
                }
#ifdef SAGE3_ROWS
            };
            if (select || Mode == SinkMode::absent || (mixed && skip_full)) tail(std::true_type{});
            else tail(std::false_type{});
#endif
            if (lane == 0) mbar_arrive(&s.mbar_empty[c_slot]);
            c_slot = (c_slot + 1 == STAGES) ? 0 : (c_slot + 1);
        }
#ifdef SAGE3_ROWS
        if constexpr (probe || mixed || Mode == SinkMode::adaptive) {
            if (!skip_full && (ci == 0 || ci == 3 || ci == 15 || ci == 31))
                skip_full = unit_gate(args, sum, h, w_glob*16, lane);
        }
#endif
    }
#ifdef SAGE3_ROWS
    if constexpr (probe) {
        if (lane == 0 && valid_w && skip_full) atomicAdd(votes, 1);
        if (args.selective != 0) {
            unsigned heavy = 0;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float mass = sum.l[2*r+1];
                mass += __shfl_xor_sync(ACTIVE, mass, 1);
                mass += __shfl_xor_sync(ACTIVE, mass, 2);
                int row = w_glob*16 + r*8 + (lane>>2);
                unsigned weight = 0;
                if (row < args.tq && !(lane & 3)) {
                    const float shift = args.shift[size_t(h)*args.tq + row] - sum.base[r];
                    // Estimate the share of rows near a BF16 rounding edge.
                    // Extrapolate the sample mass over the remaining keys.
                    // This estimate only controls which exact path runs.
                    // 65536 approximates 128 BF16 channels times the
                    // reciprocal spacing, with headroom for partial mass.
                    int sampled = min(CHUNK, args.tk - c_diag*CHUNK);
                    float risk = exp2f(shift) * (float(sampled)/args.tk) * 65536.f;
                    weight = __float2uint_rn(256.f * __saturatef(risk / mass));
                }
                heavy += __reduce_add_sync(ACTIVE, weight);
            }
            if (!lane && heavy) {
                atomicAdd(votes+1, heavy);
                if (args.selective == HEAD_RISK) atomicAdd(head_risk(args, votes+2)+h, heavy);
            }
        }
        return;
    }
#endif

#ifdef SAGE3_ROWS
    const bool check_rounding = select || (mixed && skip_full);
#endif
    if (valid_w) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int row = w_glob * 16 + r * 8 + (lane >> 2);
#ifdef SAGE3_ROWS
            int head = h;
            if constexpr (repair) {
                int id = r ? row1 : row0;
                head = id / args.tq;
                row = id < 0 ? args.tq : id - head*args.tq;
            }
            [[maybe_unused]] bool retry = false;
#else
            int head = h;
#endif
            if (row < args.tq) {
#ifdef SAGE3_PARTS
                // Only the underfilled wave gets temporary storage. Carry
                // centered V, both denominators and the base in FP32.
                int start = args.first_tile*192;
                float *dst = args.partials + ((size_t(args.part)*args.h+h)*(args.tq-start)+row-start)*132;
                float mass = sum.l[2*r+1];
                mass += __shfl_xor_sync(0xfu << (lane & 28),mass,1);
                mass += __shfl_xor_sync(0xfu << (lane & 28),mass,2);
                if (!(lane&3)) {
                    dst[128] = sum.l[2*r];
                    dst[129] = mass;
                    dst[130] = sum.base[r];
                }
#pragma unroll
                for (int j=0; j<16; ++j)
                    reinterpret_cast<float2*>(dst)[4*j+(lane&3)] = make_float2(sum.o[j][2*r],sum.o[j][2*r+1]);
                continue;
#endif
                float l = sum.l[2 * r];
                float inv = l > 1.e-20f ? __frcp_rn(l) : 0.f;
#ifdef SAGE3_ROWS
                // The normalizer of the quantized PV product only normalizes
                // centered V. Include the zero-valued sink AFTER restoring V.
                float gate = 1.f;
                [[maybe_unused]] float lower = 1.f;
                if (check_rounding) {
                    const float shift = args.shift[size_t(h)*args.tq + row] - sum.base[r];
                    float partial = sum.l[2*r+1];
                    partial += __shfl_xor_sync(0xfu << (lane & 28), partial, 1);
                    partial += __shfl_xor_sync(0xfu << (lane & 28), partial, 2);
                    lower = gate_floor(partial, shift);
                    retry = lower < 0.f;
                }
                if (!skip_full) {
                    float mass = sum.l[2*r+1];
                    mass += __shfl_xor_sync(0xfu << (lane & 28), mass, 1);
                    mass += __shfl_xor_sync(0xfu << (lane & 28), mass, 2);
#ifdef SAGE3_LAYOUT
                    const float shift = shifted_sink(args,size_t(head)*args.tq+row) - sum.base[r];
#else
                    const float shift = args.shift[size_t(head)*args.tq + row] - sum.base[r];
#endif
                    gate = mass / (mass + exp2f(shift));
                }
#ifdef SAGE3_LAYOUT
                if (l == 0.f) {
                    // A completely masked row carries no V anchor.
                    BF *zero = args.out + (size_t(row)*args.h+head)*128;
#pragma unroll
                    for (int j=0; j<16; ++j)
                        reinterpret_cast<uint32_t*>(zero)[j*4+(lane&3)]=0;
                    continue;
                }
#endif
#endif
                BF *o = args.out + (size_t(row) * args.h + head) * 128;
#pragma unroll
                for (int j = 0; j < 16; j++) {
                    float2 bias=__bfloat1622float2(s.bias[j*4+(lane&3)]);
#ifdef SAGE3_ROWS
                    if (check_rounding) {
                        retry |= changed(fmaf(sum.o[j][2*r],inv,bias.x), lower);
                        retry |= changed(fmaf(sum.o[j][2*r+1],inv,bias.y), lower);
                    }
#endif
                    reinterpret_cast<__nv_bfloat162*>(o)[j * 4 + (lane & 3)] =
#ifdef SAGE3_ROWS
                        __floats2bfloat162_rn(gate*fmaf(sum.o[j][2*r],inv,bias.x), gate*fmaf(sum.o[j][2*r+1],inv,bias.y));
#else
                        __floats2bfloat162_rn(fmaf(sum.o[j][2*r],inv,bias.x), fmaf(sum.o[j][2*r+1],inv,bias.y));
#endif
                }
            }
#ifdef SAGE3_ROWS
            if (check_rounding) {
                retry = __any_sync(0xfu << (lane & 28),retry);
                enqueue(Bucket(args,votes,kv,band), lane, h*args.tq + row, retry);
            }
#endif
        }
    }
}
