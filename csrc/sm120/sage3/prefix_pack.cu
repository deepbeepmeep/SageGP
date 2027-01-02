// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Calibrate per bank but pack directly from a cached prefix and live body.
#define SAGE3_LENGTH_PACK
#include "packing.cu"

namespace sage3_pack {
#define KEY(name, method) \
extern "C" __global__ void __launch_bounds__(128,5) name( \
    const BF* x, const float* mean, const float* signs, const uint4* spread, uint8_t* out, \
    int n,int h,int pitch,float factor,const BF* prefix,int p) { \
    pack<true,4,true,Direct,method,true>(x,mean,signs,spread,out,n,h,pitch,factor,nullptr,prefix,p); \
}
KEY(prefix_key5,5)
KEY(prefix_key6,6)
extern "C" __global__ void __launch_bounds__(256,1) prefix_value(
    const BF* x, uint8_t* packed, BF* means,int n,int h,int blocks,float weight,const BF* prefix,int p) {
    pack_v<Direct,6,true>(x,packed,means,n,h,blocks,6,weight,nullptr,prefix,p);
}
}
