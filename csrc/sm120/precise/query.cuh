// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0.
// Q points to BF16 NHD input here. Each lane handles 16 channels
// across eight rows, with the original 32-row scale.
static_assert(CTA_Q == 128 && WARP_Q == 32 && head_dim == 128);
const auto raw_q = reinterpret_cast<const nv_bfloat16*>(Q);

uint4 words[8][2];
constexpr bool per_lane = Q_GRAN == QuantGranularity::kPerThread;
uint32_t peak[2] = {};
#pragma unroll
for (int i=0; i<8; ++i) {
    const uint32_t r = Q_load_idx_lane_base + 4*i;
    const auto offset = r*stride_seq_q + head_id*stride_h_q + (lane_id&7)*16;
#pragma unroll
    for (int j=0; j<2; ++j) {
        uint4 w = r<qo_len ? reinterpret_cast<const uint4*>(raw_q+offset)[j] : make_uint4(0,0,0,0);
        words[i][j] = w;
#pragma unroll
        for (int c=0; c<4; ++c) {
            uint32_t u = reinterpret_cast<uint32_t*>(&w)[c] & 0x7fff7fff;
            const int part = per_lane ? (i & 1) : 0;
            peak[part] = max(peak[part], max(u & 0xffff, u>>16));
        }
    }
}
float inv[2], q_scale;
if constexpr (per_lane) {
    // Ada uses eight Q scales per 32 rows. The loader owns one row
    // residue per group of eight lanes. MMA consumes one per quad.
    float unit[2];
#pragma unroll
    for (int j=0; j<2; ++j) {
#pragma unroll
        for (int x=4; x; x>>=1)
            peak[j] = max(peak[j], __shfl_xor_sync(0xffffffff, peak[j], x));
        // The per-thread packer contracts the scale and its epsilon.
        // An intermediate FP32 rounding changes the output on real inputs.
        unit[j] = __fmaf_rn(__uint_as_float(peak[j]<<16), 1.f/127.f, 1.e-7f);
        inv[j] = unit[j];
    }
    const float a = __shfl_sync(0xffffffff, unit[0], (lane_id/4%4)*8);
    const float b = __shfl_sync(0xffffffff, unit[1], (lane_id/4%4)*8);
    q_scale = lane_id < 16 ? a : b;
} else {
    const float hi = max(1.e-7f, __uint_as_float(__reduce_max_sync(0xffffffff, peak[0])<<16));
    q_scale = hi / 127.f;
    inv[0] = 127.f / hi;
}
#pragma unroll
for (int i=0; i<8; ++i) {
    uint4 packed;
#pragma unroll
    for (int j=0; j<4; ++j) {
        const auto src = reinterpret_cast<nv_bfloat16*>(&words[i][j/2]) + (j&1)*4;
        char4 bytes;
#pragma unroll
        for (int c=0; c<4; ++c) {
            float x;
            if constexpr (per_lane)
                asm("div.full.f32 %0,%1,%2;" : "=f"(x) : "f"(float(src[c])), "f"(inv[i&1]));
            else x = __fmul_rn(float(src[c]),inv[0]);
            reinterpret_cast<signed char*>(&bytes)[c] = per_lane ?
                __float2int_rz(x + (x >= 0.f ? .5f : -.5f)) : __float2int_rn(x);
        }
        reinterpret_cast<char4*>(&packed)[j] = bytes;
    }
    const uint32_t pos = smem_Q.get_permuted_offset(warp_id*32 + lane_id/8 + i*4, lane_id%8);
    reinterpret_cast<uint4*>(smem)[pos] = packed;
}
__syncthreads();
