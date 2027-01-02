// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Separate image and ABI. Keep the unmasked grouped kernels unchanged.
#define SAGE3_LAYOUT
#include "grouped.cu"

namespace grouped {
// One scalar per head and query. Center a floating bias on *visible*
// keys before converting it to score units. A constant offset must not
// erase the QK signal, including when a mask stores very negative values.
extern "C" __global__ void bias_peak(DenseArgs a, float *out) {
    int row = blockIdx.x, head = blockIdx.y;
    int n = a.repeated ? a.tk : min(a.tk,max(0,*a.length));
    int origin = row+a.alignment;
    int start = a.left<0 ? 0 : int(max(0LL,min((long long)n,(long long)origin-a.left)));
    int stop = a.right<0 ? n : int(max(0LL,min((long long)n,(long long)origin+a.right+1)));
    float peak = -INFINITY;
    for (int col=start+threadIdx.x; col<stop; col+=32) {
        long long index=head*a.head_stride+row*a.row_stride+col*a.key_stride;
        peak=fmaxf(peak,read_bias(a,index));
    }
#pragma unroll
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(ACTIVE,peak,d));
    if (!threadIdx.x) out[size_t(head)*a.tq+row]=isfinite(peak)?peak:0.f;
}

template<int Warps, SinkMode Kind>
__device__ __forceinline__ void run(DenseArgs a) {
    if (a.repeated) {
        // The last physical tile is also the first wholly repeated one.
        a.repeated = min(a.pitch,max(1,(*a.length+63)/64));
    } else {
        a.tk = min(a.tk,max(0,*a.length));
        a.nb = (a.tk+63)/64;
    }
    if (!a.tk) {
        const int base = (a.first_tile+blockIdx.x)*Warps*16;
        for (int i=threadIdx.x; i<Warps*16*16; i+=blockDim.x) {
            int row = base + i/16;
            if (row<a.tq)
                reinterpret_cast<uint4*>(a.out)[(size_t(row)*a.h+blockIdx.y)*16+(i&15)] = {};
        }
        return;
    }
    full4_dense_core<Warps,3,160,Kind>(a);
}
#define LAYOUT(name, warps, mode) \
extern "C" __global__ void __launch_bounds__((warps+4)*32,1) name(DenseArgs a) { \
    run<warps, SinkMode::mode>(a); \
}
LAYOUT(layout_sink,12,full)
LAYOUT(layout_plain,12,absent)
LAYOUT(tail_sink,4,full)
LAYOUT(tail_plain,4,absent)
}
