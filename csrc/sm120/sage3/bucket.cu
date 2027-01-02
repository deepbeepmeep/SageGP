// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Joint prefix correction and dense traversal, with independent KV pitch.
#include "dense_common.cuh"
#define SAGE3_BUCKET
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#define BUCKET(entry) \
extern "C" __global__ void __launch_bounds__(512,1) entry(DenseArgs a, const int *length) { \
    const int capacity = a.tq; \
    a.tk = min(a.tk,max(0,*length)); \
    if (blockIdx.x==0) { \
        for (int i=threadIdx.x; i<(capacity-a.tk)*16; i+=blockDim.x) \
            reinterpret_cast<uint4*>(a.out)[(size_t(a.tk+i/16)*a.h+blockIdx.y)*16+(i&15)] = {}; \
    } \
    a.tq = a.tk; \
    a.nb = (a.tk+63)/64; \
    if (a.tk>=576 && blockIdx.x*192<a.tk) full4_dense_core<12,3,160,0>(a); \
}
namespace regular {
using namespace sol120;
#define SHORT 0
#include "probability.cuh"
#include "video.cuh"
BUCKET(bucket_joint_anchor)
#undef SHORT
}
namespace small {
using namespace sol120;
#define SHORT 1
#include "probability.cuh"
#include "video.cuh"
BUCKET(bucket_small_anchor)
#undef SHORT
}
