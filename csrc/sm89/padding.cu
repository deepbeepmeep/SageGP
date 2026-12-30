// Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

// In compact entries tail is the retained prefix capacity. The original
// entries keep their ABI with tail selecting masked or repeated.
#define ENTRY(name, D, T, gran, compact) \
extern "C" __global__ void name(int8_t* q, int8_t* k, int8_t* v, T* out, float* qs, float* ks, float* vs, \
    const int* lengths, int tail, int rows, int keys, int groups, int bq, int tq, int hq, int bk, int tk, int hk, \
    int bv, int hv, int dv, int bo, int to, int ho, float scale) { \
  const int capacity = compact ? tail : keys; \
  const bool repeated = compact || tail; \
  const uint32_t live = min(capacity, max(0, lengths[blockIdx.z])); \
  if (!repeated && !live) { \
    for (int r = blockIdx.x * 64 + threadIdx.y; r < min(rows, (blockIdx.x+1)*64); r += 4) \
      for (int c = threadIdx.x; c < D; c += 32) out[blockIdx.z*bo+r*to+blockIdx.y*ho+c] = T(0.f); \
    return; \
  } \
  qk_int_sv_f8_attn_kernel<64, 64, 16, 64, D, DataType::kInt8, QuantGranularity::gran, QuantGranularity::gran, \
      float, true, T, ComputeUnit::kCudaCore, MaskMode::kNone, false, true, false, true, compact>( \
      q,k,v,out,nullptr,qs,ks,vs,nullptr,rows,keys,groups,bq,tq,hq,bk,tk,hk,bv,hv,dv,bo,to,ho,scale,live,repeated,capacity); \
}
#define TYPES(gran, suffix) \
  ENTRY(padding_64_bf16_##suffix, 64, nv_bfloat16, gran, false) \
  ENTRY(padding_128_bf16_##suffix, 128, nv_bfloat16, gran, false) \
  ENTRY(padding_64_fp16_##suffix, 64, half, gran, false) \
  ENTRY(padding_128_fp16_##suffix, 128, half, gran, false) \
  ENTRY(compact_64_bf16_##suffix, 64, nv_bfloat16, gran, true) \
  ENTRY(compact_128_bf16_##suffix, 128, nv_bfloat16, gran, true) \
  ENTRY(compact_64_fp16_##suffix, 64, half, gran, true) \
  ENTRY(compact_128_fp16_##suffix, 128, half, gran, true)
#if __CUDA_ARCH__ == 890
TYPES(kPerThread, thread)
#else
TYPES(kPerWarp, warp)
#endif
