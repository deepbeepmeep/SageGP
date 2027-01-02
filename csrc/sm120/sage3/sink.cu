// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
#include <cuda_bf16.h>
// This epilogue is also useful to the buffered Sage2 and Precise kernels.
// Keep the PyTorch rounding sequence, including the BF16 result before scaling.
// Compile this translation unit without --use_fast_math.
extern "C" __global__ void scale_sinks(__nv_bfloat16 *out, const float *lse,
    const float *correction, const float *sinks, int rows, int heads) {
    const int row = blockIdx.x * 32 + threadIdx.x / 8;
    if (row >= rows) return;
    const int h = blockIdx.y;
    const int i = h*rows+row;
    const float sum = __fadd_rn(lse[i],correction[i]);
    const float delta = __fsub_rn(__fmul_rn(sum,0.6931471805599453f),sinks[h]);
    const float gate = __fdiv_rn(1.f,__fadd_rn(1.f,expf(-delta)));
    auto p = reinterpret_cast<uint4*>(out)+(size_t(row)*heads+h)*16+2*(threadIdx.x&7);
#pragma unroll
    for (int j=0; j<2; ++j) {
        uint4 u=p[j];
        auto v=reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
        for (int c=0; c<8; ++c) v[c]=__float2bfloat16_rn(__bfloat162float(v[c])*gate);
        p[j]=u;
    }
}
