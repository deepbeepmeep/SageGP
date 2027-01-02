// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Reuse the final QK and probability fragments only within one diagonal
// range. The last PV tile is still accumulated once per logical copy.
#define SAGE3_LAYOUT
#define SAGE3_REPEAT
#include "grouped.cu"

namespace grouped {
template<SinkMode Kind>
__device__ __forceinline__ void run_repeat(DenseArgs a) {
    const int blocks = min(a.pitch, max(1, (*a.length + 63) / 64));
    a.selective = a.nb - blocks + 1;
    a.nb = blocks;
    a.tk = blocks * 64;
    a.repeated = 0;
    full4_dense_core<12,3,160,Kind>(a);
}
extern "C" __global__ void __launch_bounds__(512,1) repeat_plain(DenseArgs a) {
    run_repeat<SinkMode::absent>(a);
}
extern "C" __global__ void __launch_bounds__(512,1) repeat_sink(DenseArgs a) {
    run_repeat<SinkMode::full>(a);
}
}
