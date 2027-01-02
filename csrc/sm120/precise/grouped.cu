// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Compact NHD heads. Preserve the buffered kernel's score updates and LSE units.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

#define GROUPED(name, LSE) \
extern "C" __global__ void name(int8_t *q, int8_t *k, int8_t *v, nv_bfloat16 *out, float *lse, \
    float *qs, float *ks, float *vs, const int *length, int t, int n, int h, int kv, int vrows, \
    int ost, int osh, int qst, int qsh, int first) { \
    constexpr int d = 128; \
    const int live = length ? min(n, max(0, length[0])) : n; \
    if (!live) { \
        const int base = (first + blockIdx.x) * 128; \
        for (int r = base + threadIdx.y; r < min(t, base + 128); r += 4) { \
            for (int c = threadIdx.x; c < d; c += 32) \
                out[r * ost + blockIdx.y * osh + c] = nv_bfloat16(0.f); \
            if (LSE && !threadIdx.x) lse[blockIdx.y * t + r] = -INFINITY; \
        } \
        return; \
    } \
    WGP_ENTER; \
    qk_int_sv_f8_attn_kernel<128,64,32,64,d,DataType::kInt8,QuantGranularity::kPerWarp, \
        QuantGranularity::kPerWarp,float,true,nv_bfloat16,ComputeUnit::kCudaCore, \
        MaskMode::kNone,LSE,true,false,true,false>(q,k,v,out,lse,qs,ks,vs,nullptr,t,n,h/kv, \
        0,qst,qsh,0,kv*d,d,0,vrows,kv*vrows,0,ost,osh,0.08838834764831845f,first,1,live); \
    WGP_EXIT; \
}
GROUPED(grouped_lse, true)
GROUPED(grouped_plain, false)
