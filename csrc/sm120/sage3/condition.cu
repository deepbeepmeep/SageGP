// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// The first 64 keys already have a separate BF16 value path. Also keep
// their dot products, using the destination as temporary storage.
#define SAGE3_DIRECT
#define SAGE3_PREFIX_SCORES
#include "dense_common.cuh"
namespace sol120 {
__device__ __forceinline__ void read_prefix(float d[8][4], const DenseArgs& a,
                                             int warp, int h, int lane) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = warp*16 + r*8 + (lane>>2);
        if (row >= a.tq) continue;
        auto src = reinterpret_cast<const float*>(a.out)+(size_t(row)*a.h+h)*64;
#pragma unroll
        for (int i=0; i<8; ++i) {
            int k = permute(i*8 + (lane&3)*2);
            d[i][2*r] = src[k];
            d[i][2*r+1] = src[k+1];
        }
    }
}
}
#define ENTRY(name,warps,stages,regs) \
extern "C" __global__ void __launch_bounds__((warps+4)*32,1) exact_##name(sol120::DenseArgs a){ \
    full4_dense_core<warps,stages,regs>(a); \
}
namespace variant_prefix {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE 64
#define COMPACT 0
#include "probability.cuh"
#include "edge.cuh"
ENTRY(prefix,12,3,160)
static_assert(sizeof(WsDenseScratch<12,3>)==72064);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}
namespace variant_wide {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 1
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "wide.cuh"
ENTRY(wide,8,2,240)
static_assert(sizeof(WsDenseScratch<8,2>)==74368);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}
namespace variant_wide_tail {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 1
#define EDGE 0
#define COMPACT 1
#include "probability.cuh"
#include "wide.cuh"
ENTRY(wide_tail,8,2,240)
static_assert(sizeof(WsDenseScratch<8,2>)==74368);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}
