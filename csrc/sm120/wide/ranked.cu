// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0.
// Reuse each output row for its query until this CTA has loaded it.
// The per-head decision lives on device, including during graph replay.
#include "qattn/wide_attention.cuh"

template<bool compact>
__device__ __forceinline__ void run(int8_t *k, half *v, nv_bfloat16 *out,
    float *qs, float *ks, float *vs, uint8_t *flags, int n, int heads) {
  if (bool(flags[blockIdx.y]) != compact) return;
  constexpr int d=256;
  qk_int_sv_f16_attn_kernel<64,64,16,64,d,DataType::kInt8,QuantGranularity::kPerWarp,
      QuantGranularity::kPerWarp,float,true,nv_bfloat16,ComputeUnit::kTensorCore,
      MaskMode::kNone,false,false,compact>(reinterpret_cast<int8_t*>(out),k,v,out,nullptr,qs,ks,
      reinterpret_cast<nv_bfloat16*>(vs), n,n,1,0,heads*d*2,d*2,0,d,n*d,0,d,n*d,0,heads*d,d,0.0625f);
}

#define ARGS int8_t *k, half *v, nv_bfloat16 *out, float *qs, float *ks, float *vs, uint8_t *flags, int n, int heads
extern "C" __global__ void ranked(ARGS) { run<true>(k,v,out,qs,ks,vs,flags,n,heads); }
extern "C" __global__ void complete(ARGS) { run<false>(k,v,out,qs,ks,vs,flags,n,heads); }
