// Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

// One key range starting at zero. The packed K rows, scale arrays and
// transposed V keep their physical pitches across graph replays. Only the
// iteration count and final score mask depend on the device length.
extern "C" __global__ void wangp_precise_padding(int8_t* q, int8_t* k, int8_t* v, nv_bfloat16* out,
    float* qs, float* ks, float* vs, const int* lengths, int t, int n, int h, int vrows,
    int ost, int osh, int qst, int qsh, int first) {
  constexpr int d = 128;
  const int live = min(n, max(0, lengths[0]));
  if (!live) {
    const int base = (first + blockIdx.x) * 128;
    for (int r = base + threadIdx.y; r < min(t, base + 128); r += 4)
      for (int c = threadIdx.x; c < d; c += 32)
        out[r * ost + blockIdx.y * osh + c] = nv_bfloat16(0.f);
    return;
  }
  WGP_ENTER;
  qk_int_sv_f8_attn_kernel<128,64,32,64,d,DataType::kInt8,QuantGranularity::kPerWarp,
      QuantGranularity::kPerWarp,float,true,nv_bfloat16,ComputeUnit::kTensorCore,
      MaskMode::kNone,false,true,false,true,false>(q,k,v,out,nullptr,qs,ks,vs,nullptr,t,n,1,
      0,qst,qsh,n*h*d,d,n*d,h*d*vrows,d*vrows,vrows,0,ost,osh,0.08838834764831845f,first,1,live);
  WGP_EXIT;
}
