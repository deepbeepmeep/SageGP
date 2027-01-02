// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Optional independent key ranges. The ordered merge reassociates FP32 sums.
#define SAGE3_LAYOUT
#define SAGE3_PARTS
#include "grouped.cu"

namespace grouped {
extern "C" __global__ void __launch_bounds__(512,1) partial_keys(DenseArgs a) {
    a.part = blockIdx.x % a.splits;
    int begin = (a.part*a.nb/a.splits);
    int end = ((a.part+1)*a.nb/a.splits);
    int live = a.repeated ? a.tk : min(a.tk,max(0,*a.length));
    a.tk = min(live,end*64)-begin*64;
    // The caller clears partials before every launch, including graph replay.
    if (a.tk<=0) return;
    a.nb = (a.tk+63)/64;
    int phys=begin;
    if (a.repeated) {
        int rep = min(a.pitch,max(1,(*a.length+63)/64));
        phys=min(begin,rep-1);
        a.repeated = rep-phys;
    }
    a.k += size_t(phys)*BLOCK_BYTES;
    a.v += size_t(phys)*BLOCK_BYTES;
    if (a.mask_kind)
        a.mask = static_cast<const uint8_t*>(a.mask)+begin*64*a.key_stride*(a.mask_kind==1 ? 1 : a.mask_kind==2 ? 4 : 2);
    a.alignment -= begin*64;
    full4_dense_core<12,3,160,SinkMode::full>(a);
}

extern "C" __global__ void merge_keys(DenseArgs a) {
    int first = a.first_tile*192, rows = a.tq-first;
    int row = blockIdx.x*8 + (threadIdx.x>>5);
    int h = blockIdx.y, d = (threadIdx.x&31)*4;
    if (row>=rows) return;
    float base=0.f, l=0.f, mass=0.f, y[4]={};
    for (int s=0; s<a.splits; ++s) {
        auto src = a.partials+((size_t(s)*a.h+h)*rows+row)*132;
        float next = fmaxf(base,src[130]);
        float old = exp2f(base-next), scale = exp2f(src[130]-next);
        base=next;
        l=fmaf(scale,src[128],l*old);
        mass=fmaf(scale,src[129],mass*old);
#pragma unroll
        for (int i=0; i<4; ++i) y[i]=fmaf(scale,src[d+i],y[i]*old);
    }
    float gate = 1.f;
    if (a.shift && mass>0.f)
        gate=mass/(mass+exp2f(shifted_sink(a,size_t(h)*a.tq+first+row)-base));
    float inv = l>1.e-20f ? __frcp_rn(l) : 0.f;
    BF *dst=a.out+(size_t(row+first)*a.h+h)*128+d;
#pragma unroll
    for (int i=0; i<4; ++i) {
        float bias=__bfloat162float(a.anchor[(h/a.ratio)*128+d+i]);
        dst[i]=__float2bfloat16_rn(l>0.f ? gate*fmaf(y[i],inv,bias) : 0.f);
    }
}
}
