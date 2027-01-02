// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
#include "dense_common.cuh"
// Distinct names give the driver a stable ABI and keep unused paths out of each kernel.
#ifdef SAGE3_WAVE
// Three 64-row CTAs instead of one 192-row CTA (two for 256-wide heads).
#define ENTRY(name,warps,stages,regs,...) \
    extern "C" __global__ void __launch_bounds__(256,1) name(DenseArgs args){ \
        full4_dense_core<4,stages,regs,##__VA_ARGS__>(args); \
    }
#else
#define ENTRY(name,warps,stages,regs,...) \
    extern "C" __global__ void __launch_bounds__((warps+4)*32,1) name(DenseArgs args){ \
        full4_dense_core<warps,stages,regs,##__VA_ARGS__>(args); \
    }

#endif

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
