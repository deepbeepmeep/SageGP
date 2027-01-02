// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// The physical head stride does not change when a shorter prefix is packed.
#define SAGE3_LENGTH_PACK
#include "packing.cu"

namespace sage3_pack {
#define KEY(name, method) \
extern "C" __global__ void __launch_bounds__(128,5) name( \
    const BF* x, const float* mean, const float* signs, const uint4* spread, uint8_t* out, \
    int n,int h,int pitch,float factor,const int* length) { \
    int live=min(n,max(0,*length)); \
    if (blockIdx.x*64<live) pack<true,4,true,Direct,method>(x,mean,signs,spread,out,live,h,pitch,factor,nullptr); \
}
#define VALUE(name, trials) \
extern "C" __global__ void __launch_bounds__(256,1) name(const BF* x, uint8_t* packed, BF* means, \
    int n,int h,int blocks,float weight,const int* length) { \
    int live=min(n,max(0,*length)); \
    if (blockIdx.x*64<live) pack_v<Direct,trials>(x,packed,means,live,h,blocks,trials,weight,nullptr); \
}
KEY(keyLength5,5)
KEY(keyLength6,6)
VALUE(valueLength5,5)
VALUE(valueLength8,8)
}
