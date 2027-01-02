// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

// NHD, one batch, matched head counts. Pack Q from BF16 directly
// into the tensor core shared layout. Retain the device's Q and K granularity.
#ifdef SAGEGP_THREAD
constexpr auto gran = QuantGranularity::kPerThread;
#else
constexpr auto gran = QuantGranularity::kPerWarp;
#endif
extern "C" __global__ void repeated_fused(int8_t* q, int8_t* k, int8_t* v,
    nv_bfloat16* out, float* ks, float* vs, const int* lengths,
    int rows, int keys, int heads) {
  const uint32_t live = min(keys, max(0, *lengths));
  qk_int_sv_f8_attn_kernel<128, 64, 32, 64, 128, DataType::kInt8,
      gran, gran,
      float, true, nv_bfloat16, ComputeUnit::kCudaCore, MaskMode::kNone,
      false, true, false, true, false>(
      q,k,v,out,nullptr,nullptr,ks,vs,nullptr,rows,keys,1,0,heads*128,128,
      0,heads*128,128,0,keys,heads*keys,0,heads*128,128,
      0.08838834764831845f,live,true,keys);
}
