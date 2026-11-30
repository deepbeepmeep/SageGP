// Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

// The precise kernel over all the keys with each query row's log2-sum-exp (lse (heads, t)): the passes of an attention split by keys
// (a cached prefix, then the new keys) merged by their log-sum-exps afterwards. The arguments of wangp_dense_nvfp4_strided_q with lse.
template<bool mixed>
__device__ __forceinline__ void attend_lse(int8_t* q, int8_t* k, int8_t* v, nv_bfloat16* out, float* lse,
    float* qs, float* ks, float* vs, int t, int n, int h, int vrows, int ost, int osh, int qst, int qsh, int first) {
  constexpr int d = 128;
  qk_int_sv_f8_attn_kernel<128,64,32,64,d,DataType::kInt8,QuantGranularity::kPerWarp,
      QuantGranularity::kPerWarp,float,true,nv_bfloat16,ComputeUnit::kTensorCore,
      MaskMode::kNone,true,true,false,true,mixed>(q,k,v,out,lse,qs,ks,vs,nullptr,t,n,1,
      0,qst,qsh,n*h*d,d,n*d,h*d*vrows,d*vrows,vrows,0,ost,osh,0.08838834764831845f,first);
}

extern "C" __global__ void wangp_dense_precise_lse(int8_t* q, int8_t* k, int8_t* v, nv_bfloat16* out, float* lse,
    float* qs, float* ks, float* vs, uint8_t* mixed_heads, int t, int n, int h, int vrows,
    int ost, int osh, int qst, int qsh, int first) {
  if (mixed_heads[blockIdx.y])
    attend_lse<true>(q,k,v,out,lse,qs,ks,vs,t,n,h,vrows,ost,osh,qst,qsh,first);
  else
    attend_lse<false>(q,k,v,out,lse,qs,ks,vs,t,n,h,vrows,ost,osh,qst,qsh,first);
}
