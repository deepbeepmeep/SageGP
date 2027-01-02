// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0.
// Q occupies the first half of each BF16 output row. One CTA owns all its writes.
// Centered INT8 keys and buffered FP8 values in NHD layout.
// Skip redundant softmax updates while keeping the original running maxima.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

extern "C" __global__ void centered(int8_t* q, int8_t* k, int8_t* v, nv_bfloat16* out,
    float* qs, float* ks, float* vs, int t, int n, int h, int vrows, int first) {
  constexpr int d=128;
  WGP_ENTER;
  qk_int_sv_f8_attn_kernel<128,64,32,64,d,DataType::kInt8,QuantGranularity::kPerWarp,
      QuantGranularity::kPerWarp,float,true,nv_bfloat16,ComputeUnit::kCudaCore,
      MaskMode::kNone,false,true,false,true,false>(q,k,v,out,nullptr,qs,ks,vs,nullptr,t,n,1,
      0,h*d*2,d*2,0,h*d,d,0,vrows,h*vrows,0,h*d,d,0.08838834764831845f,first);
  WGP_EXIT;
}
