// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
#include "fragments.cuh"
namespace sol120 {
__device__ __forceinline__ uint32_t encode_prob(const float d[4][4], int r, float bias, float alpha) {
    uint32_t code;

    float a[8];
#pragma unroll
    for (int i=0;i<4;i++) {
        a[i*2]=fmaf(d[i][r],alpha,bias);
        a[i*2+1]=fmaf(d[i][r+1],alpha,bias);
    }
    asm("{ .reg .b16 le,lo,he,ho; .reg .b32 even,odd;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 le,%3,%1;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 lo,%4,%2;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 he,%7,%5;"
        " cvt.rn.satfinite.relu.e4m3x2.f32 ho,%8,%6;"
        " mov.b32 even,{le,he}; mov.b32 odd,{lo,ho};"
        " mad.lo.u32 %0,odd,16,even; }"
        : "=r"(code): "f"(a[0]),"f"(a[1]),"f"(a[2]),"f"(a[3]),
        "f"(a[4]),"f"(a[5]),"f"(a[6]),"f"(a[7]));
    return code;
}


struct DenseArgs {
    const uint8_t *q, *k, *v, *kc;
    BF *out;
    int tq, tk, h, nq, nb, padded;
    float tail_delta;
    float init,sl,slope,offset,center;
};

__device__ __forceinline__ void mbar_init(uint64_t *mbar, int count) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t *mbar, uint32_t bytes) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *mbar) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
__device__ __forceinline__ void tma_bulk_1d(void *dst_smem, const void *src_gmem, uint32_t bytes, uint64_t *mbar) {
    uint32_t dst_addr = uint32_t(__cvta_generic_to_shared(dst_smem));
    uint32_t mbar_addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(src_gmem), "r"(bytes), "r"(mbar_addr) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *mbar, int phase) {
    uint32_t addr = uint32_t(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra.uni LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

}
// Distinct names give the driver a stable ABI and keep unused paths out of each kernel.
#define ENTRY(name,warps,stages,regs,...) \
    extern "C" __global__ void __launch_bounds__((warps+4)*32,1) name(DenseArgs args){ \
        full4_dense_core<warps,stages,regs,##__VA_ARGS__>(args); \
    }

namespace variant_joint {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(joint_p,12,3,160,1)
ENTRY(joint_v,12,3,160,2)
ENTRY(joint,12,3,160,0)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_split {
using namespace sol120;
#define SHORT 0
#define STORAGE 1
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(split_p,12,3,160,1)
ENTRY(split_v,12,3,160,2)
ENTRY(split,12,3,160,0)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_shared {
using namespace sol120;
#define SHORT 0
#define STORAGE 2
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(shared_p,12,3,160,1)
ENTRY(shared_v,12,3,160,2)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_small {
using namespace sol120;
#define SHORT 1
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(small,12,3,160,0)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_small_split {
using namespace sol120;
#define SHORT 1
#define STORAGE 1
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(small_split,12,3,160,0)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_small_shared {
using namespace sol120;
#define SHORT 1
#define STORAGE 2
#define GROUPED 0
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(small_shared_p,12,3,160,1)
ENTRY(small_shared_v,12,3,160,2)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_visual {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 1
#define WIDE 0
#define EDGE 0
#define COMPACT 0
#include "probability.cuh"
#include "video.cuh"
ENTRY(visual,12,3,160)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_visual_tail {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 1
#define WIDE 0
#define EDGE 0
#define COMPACT 1
#include "probability.cuh"
#include "video.cuh"
ENTRY(visual_tail,12,3,160)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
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

namespace variant_suffix {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE -64
#define COMPACT 0
#include "probability.cuh"
#include "edge.cuh"
ENTRY(suffix,12,3,160)
static_assert(sizeof(WsDenseScratch<12,3>)==72064);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}

namespace variant_suffix128 {
using namespace sol120;
#define SHORT 0
#define STORAGE 0
#define GROUPED 0
#define WIDE 0
#define EDGE -128
#define COMPACT 0
#include "probability.cuh"
#include "edge.cuh"
ENTRY(suffix128,12,3,160)
static_assert(sizeof(WsDenseScratch<12,3>)==88448);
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
