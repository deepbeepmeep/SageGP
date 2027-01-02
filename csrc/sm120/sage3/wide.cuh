// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
struct alignas(128) PairBuf {
    uint8_t k[4 * BLOCK_BYTES];
    uint8_t v[4 * BLOCK_BYTES];
};

template<int CWARPS, int STAGES>
struct alignas(128) WsDenseScratch {
    PairBuf pair[STAGES];
    __nv_bfloat162 bias[128];
    uint64_t mbar_full[STAGES];
    uint64_t mbar_empty[STAGES];
};

template<int CWARPS, int STAGES, int CREGS>
__device__ __forceinline__ void full4_dense_core(DenseArgs args) {
    extern __shared__ __align__(128) uint8_t workspace[];
    auto &s = *reinterpret_cast<WsDenseScratch<CWARPS, STAGES>*>(workspace);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qm = blockIdx.x
#ifdef SAGE3_WAVE
        + args.padded
#endif
        , h = blockIdx.y * 2;

    auto first=reinterpret_cast<uint4 (*)[16]>(&s.pair[1]);

    // Read the original 64 V rows once per CTA. Store rows in the K score
    // order so the 16x8 output of QK feeds BF16 tensor cores directly.
    for(int u=threadIdx.x;u<2048;u+=blockDim.x){
        int row=u>>4, col=u&15;
        const auto src=reinterpret_cast<const uint4*>(args.kc)+(size_t(permute(row&63))*args.h+h+(row>>6))*16;
        first[row][col^(row&7)]=src[col];
    }
    if (threadIdx.x < 128) {
        size_t row=(size_t(qm)*CWARPS*16*args.h+h);
#ifdef SAGE3_DIRECT
        s.bias[threadIdx.x]=reinterpret_cast<const __nv_bfloat162*>(args.anchor)[h*64+threadIdx.x];
#else
        s.bias[threadIdx.x]=reinterpret_cast<__nv_bfloat162*>(args.out)[row*64+threadIdx.x];
#endif
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < STAGES; i++) {
            mbar_init(&s.mbar_full[i], 1);
            mbar_init(&s.mbar_empty[i], CWARPS);
        }
    }
    __syncthreads();

    const int n_chunks = (args.nb + 63) / 64;
    const int c_diag = 0;

    if (warp >= CWARPS) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
        if (warp == CWARPS && lane == 0) {
            const uint8_t *k_head = args.k + size_t(h & ~1) * args.nb * BLOCK_BYTES;
            const uint8_t *v_head = args.v + size_t(h) * args.nb * BLOCK_BYTES;


            int p_slot = 0, p_issued = 0;


            for (int ci = 0; ci < n_chunks; ci++) {
                const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
                const int blk_start = cblk * 64;
                const int blk_count = min(64, args.nb - blk_start);

                for (int local = 0; local < blk_count; local += 2) {
                    if (p_issued >= 1) {
                        mbar_wait(&s.mbar_empty[p_slot], ((p_issued-1)>>1)&1);

                    }
                    int blk_abs = blk_start + local;
                    uint32_t nb_here = (local + 1 < blk_count) ? (2 * BLOCK_BYTES) : BLOCK_BYTES;
                    mbar_expect_tx(&s.mbar_full[p_slot], 4 * nb_here);
                    tma_bulk_1d(s.pair[p_slot].k, k_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    tma_bulk_1d(s.pair[p_slot].k + 2*BLOCK_BYTES, k_head + size_t(args.nb+blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    tma_bulk_1d(s.pair[p_slot].v, v_head + size_t(blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
                    tma_bulk_1d(s.pair[p_slot].v + 2*BLOCK_BYTES, v_head + size_t(args.nb+blk_abs) * BLOCK_BYTES, nb_here, &s.mbar_full[p_slot]);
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
    RowTile q[2];
#pragma unroll
    for(int u=0;u<2;++u) q[u] = valid_w ? load_rows(args.q + (size_t((h&~1)+u) * (args.nq * 8) + w_glob) * Q16_BYTES, lane) : RowTile{};
    Output sum = {}, other = {};
#if !(COMPACT)
    // Last 16 bytes of the unused Q16 record of the first half-head.
    const float* scale=reinterpret_cast<const float*>(args.q + size_t((h&~1)+1)*args.nq*8*Q16_BYTES-16);
    args.init=scale[0]; args.slope=scale[1]; args.center=scale[2];
#endif

    int c_slot = 0;
    uint32_t c_fphase = 0;
    const int tail_rem = args.tk & 63;

    sum.base[0]=sum.base[1]=4.f;
    mbar_wait(&s.mbar_full[c_slot],c_fphase);
    {
        const auto &pb=s.pair[c_slot];
        float d[8][4]={};
#ifdef SAGE3_PREFIX_SCORES
        read_prefix(d, args, w_glob, h, lane);
#else
        scores64(d,q[0],pb.k,lane);
        scores64(d,q[1],pb.k+2*BLOCK_BYTES,lane);
#endif
        float mass[2]={};
#pragma unroll
        for(int r=0;r<2;r++){
            float peak=-INFINITY;
#pragma unroll
            for(int i=0;i<8;i++) peak=fmaxf(peak,fmaxf(d[i][2*r],d[i][2*r+1]));
            float base=fmaxf(0.f,ceilf(max_quad(peak)*SL2*0.7071067811865475f-12.f));
            other.base[r]=sum.base[r]=base;
#pragma unroll
            for(int i=0;i<8;i++){
#pragma unroll
                for(int j=0;j<2;j++){
                    float a=exp2f(fmaf(d[i][2*r+j],SL2*0.7071067811865475f,-base))*args.init;
                    d[i][2*r+j]=a;
                    mass[r]+=a;
                }
            }
            mass[r]+=__shfl_xor_sync(ACTIVE,mass[r],1);
            mass[r]+=__shfl_xor_sync(ACTIVE,mass[r],2);
            sum.l[2*r]=sum.l[2*r+1]=mass[r];
        }
        // m16n8k16 A is in the same row-pair fragment layout as d.
#pragma unroll
        for(int i=0;i<4;i++){
            uint32_t a[4];
#pragma unroll
            for(int u=0;u<4;u++){
                auto &z=d[2*i+u/2][(u%2)*2];
                auto b=__floats2bfloat162_rn(z,d[2*i+u/2][(u%2)*2+1]);
                a[u]=*reinterpret_cast<uint32_t*>(&b);
            }
#pragma unroll
            for (int j=0;j<16;j++){
                uint32_t b,c;
                uint32_t addr=uint32_t(__cvta_generic_to_shared(&first[16*i+(lane&15)][j^(lane&7)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             :"=r"(b),"=r"(c):"r"(addr));
                auto z=sum.o[j];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                    :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b),"r"(c));
            }
#pragma unroll
            for (int j=0;j<16;j++){
                uint32_t b,c;
                uint32_t addr=uint32_t(__cvta_generic_to_shared(&first[64+16*i+(lane&15)][j^(lane&7)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             :"=r"(b),"=r"(c):"r"(addr));
                auto z=other.o[j];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                    :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b),"r"(c));
            }
        }
#pragma unroll
        for(int j=0;j<16;j++){
            float2 bias=__bfloat1622float2(s.bias[j*4+(lane&3)]);
#pragma unroll
            for(int r=0;r<2;r++){
                sum.o[j][2*r]-=bias.x*mass[r];
                sum.o[j][2*r+1]-=bias.y*mass[r];
            }
        }
#pragma unroll
        for(int j=0;j<16;j++){
            float2 bias=__bfloat1622float2(s.bias[64+j*4+(lane&3)]);
#pragma unroll
            for(int r=0;r<2;r++){
                other.o[j][2*r]-=bias.x*mass[r];
                other.o[j][2*r+1]-=bias.y*mass[r];
            }
        }
        if(lane==0)mbar_arrive(&s.mbar_empty[1]);
        consume_k64_dense<false>(pb.k+BLOCK_BYTES,pb.v+BLOCK_BYTES,q,sum,other,0u,64,lane,args);
        if(lane==0)mbar_arrive(&s.mbar_empty[c_slot]);
        c_slot=1;
    }


#pragma unroll 1
    for (int ci = 0; ci < n_chunks; ci++) {
        const int cblk = (ci == 0) ? c_diag : (ci - (ci <= c_diag));
        const int blk_start = cblk * 64;
        const int blk_count = min(64, args.nb - blk_start);


        const bool is_last_chunk = (blk_start + blk_count == args.nb);
        const int fast_end = (is_last_chunk && (tail_rem != 0 || (blk_count & 1)))
                                 ? ((blk_count - 1) & ~1)
                                 : blk_count;
#pragma unroll 1
        for (int local = (ci==0?2:0); local < fast_end; local += 2) {
            mbar_wait(&s.mbar_full[c_slot], c_fphase);
            c_fphase ^= int(c_slot==STAGES-1);
            const PairBuf &pb = s.pair[c_slot];
            uint32_t sm0 = 0u;
            uint32_t sm1 = 0u;
            consume_k64_dense<false>(pb.k, pb.v, q, sum, other, sm0, 64, lane,args);
            consume_k64_dense<false>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, other, sm1, 64, lane,args);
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
            consume_k64_dense<true>(pb.k, pb.v, q, sum, other, 0u, tv0, lane,args);
            if (local + 1 < blk_count) {
                int blk1 = blk0 + 1;
                int tv1 = (blk1 == args.nb - 1 && tail_rem) ? tail_rem : 64;
                consume_k64_dense<true>(pb.k + BLOCK_BYTES, pb.v + BLOCK_BYTES, q, sum, other, 0u, tv1, lane,args);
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
                    float2 bias2=__bfloat1622float2(s.bias[64+j*4+(lane&3)]);
                    reinterpret_cast<__nv_bfloat162*>(o+128)[j * 4 + (lane & 3)] =
                        __floats2bfloat162_rn(fmaf(other.o[j][2*r],inv,bias2.x), fmaf(other.o[j][2*r+1],inv,bias2.y));
                }
            }
        }
    }
}
