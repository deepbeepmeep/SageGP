// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// One grid for the full input, including a partially occupied last CTA.
// Each CTA owns the output rows used to initialize its anchor and score metadata.
#define SAGE3_DIRECT
#include "dense_common.cuh"
static_assert(sizeof(sol120::DenseArgs)==88);
#define DIRECT(name, stages) \
extern "C" __global__ void __launch_bounds__(512,1) name(sol120::DenseArgs a){ \
    full4_dense_core<12,stages,160>(a); \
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
DIRECT(single_prefix,3)
DIRECT(deep_prefix,4)
static_assert(sizeof(WsDenseScratch<12,3>)==72064);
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
DIRECT(single_visual_tail,3)
DIRECT(deep_visual_tail,4)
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
DIRECT(single_visual,3)
DIRECT(deep_visual,4)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
#undef SHORT
#undef STORAGE
#undef GROUPED
#undef WIDE
#undef EDGE
#undef COMPACT
}
