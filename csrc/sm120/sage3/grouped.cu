// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
// Grouped FP4 attention adapted from the dense Sol-Attn2 path, see NOTICE.md.
#include <type_traits>
#include "dense_common.cuh"

namespace grouped {
using namespace sol120;
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
struct DenseArgs {
    const uint8_t *q, *k, *v;
    const BF *anchor;
    BF *out;
    const float *shift;
    int tq, tk, h, nq, nb, first, ratio;
    float slope, center;
#ifdef SAGE3_LENGTHS
    int selective;
    const int *length;
#else
    int selective;  // Former trailing argument padding. Zero keeps the original routing.
#endif
#ifdef SAGE3_LAYOUT
    const int *length;
    const void *mask;
    long long head_stride, row_stride, key_stride;
    int mask_kind, left, right, pitch;
    int first_tile, row_base, repeated, alignment;
    const float *peak;
#ifdef SAGE3_PARTS
    float *partials;
    int splits, part;
#endif
#endif
};
#ifdef SAGE3_PARTS
static_assert(sizeof(DenseArgs)==184);
#elif defined(SAGE3_LAYOUT)
static_assert(sizeof(DenseArgs)==168);
#elif defined(SAGE3_LENGTHS)
static_assert(sizeof(DenseArgs)==96);
#else
static_assert(sizeof(DenseArgs)==88);
#endif
#ifdef SAGE3_LAYOUT
__device__ __forceinline__ float read_bias(const DenseArgs& a, long long i) {
    if (a.mask_kind==2) return static_cast<const float*>(a.mask)[i];
    if (a.mask_kind==3) return __bfloat162float(static_cast<const BF*>(a.mask)[i]);
    return __half2float(static_cast<const __half*>(a.mask)[i]);
}
__device__ __forceinline__ float shifted_sink(const DenseArgs& a, size_t i) {
    return a.peak ? a.shift[i]-a.peak[i]*1.4426950408889634f : a.shift[i];
}
#endif
enum class SinkMode { full, probe, adaptive, absent, select, repair, mixed };

// Only the *extra* FP32 sink denominator can become redundant. A sample
// predicts whether testing is worthwhile, never whether to skip a sum.
// The actual test is per row, unanimous across a warp. A positive sink
// below half a float spacing cannot change the denominator. The sum only
// grows between exact power-of-two rebases, which also scale the sink.
__device__ __forceinline__ bool unit_gate(const DenseArgs &args, const Output &sum,
                                          int h, int row0, int lane) {
    bool done = true;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float mass = sum.l[2*r+1];
        mass += __shfl_xor_sync(ACTIVE, mass, 1);
        mass += __shfl_xor_sync(ACTIVE, mass, 2);
        int row = row0 + 8*r + (lane >> 2);
        if (row < args.tq) {
            float shift = args.shift[size_t(h)*args.tq + row] - sum.base[r];
            float binade = __uint_as_float(__float_as_uint(mass) & 0x7f800000u);
            // Leave a margin below 2^-24 and stay away from subnormal sums.
            done &= shift < 8.f && mass > 0x1p-70f && mass < INFINITY
                 && exp2f(shift) < binade * 5.94e-8f;
        }
    }
    return __all_sync(ACTIVE, done);
}

// Buckets concatenate query heads sharing one KV head and one starting
// key chunk. Each bucket owns space for every row in its original tiles.
// The count is device data, including during graph replay.
constexpr int TILE = 192;
constexpr int CHUNK = 4096;
// Version 1 allocates launch counters only. Version 2 also reserves one
// risk counter per head. The shorter query grids reuse this field as an offset.
constexpr int HEAD_RISK = 2;
constexpr int SELECT_LIMIT = 24;
struct Bucket {
    int *count;
    int *rows;
    __device__ __forceinline__ Bucket(const DenseArgs &a, int *work, int kv, int band) {
        const int tiles = (a.tq + TILE-1) / TILE;
        const int offset = a.first % CHUNK;
        const int bands = (offset + (tiles-1)*TILE) / CHUNK + 1;
        const int first = band ? (band*CHUNK-offset+TILE-1)/TILE : 0;
        count = work + kv*bands + band;
        rows = work + (a.h/a.ratio)*bands + (a.selective == HEAD_RISK ? a.h : 0) + (kv*tiles + first)*TILE*a.ratio;
    }
};

// A second pilot statistic for each query head follows the bucket
// counts in the long-sequence workspace. Row lists follow those scores.
__device__ __forceinline__ int *head_risk(const DenseArgs &a, int *counts) {
    const int tiles = (a.tq + TILE-1) / TILE;
    const int bands = ((a.first % CHUNK) + (tiles-1)*TILE) / CHUNK + 1;
    return counts + (a.h/a.ratio)*bands;
}

// Load two independent rows from the same packed queries used by pass one.
// Each quad supplies four words per row and two 32-bit groups of E4M3 scales.
__device__ __forceinline__ RowTile gather_rows(const DenseArgs &a, int row0, int row1, int lane) {
    RowTile q = {};
#pragma unroll
    for (int r=0; r<2; ++r) {
        int id = max(0, r ? row1 : row0);
        int h = id / a.tq;
        int row = id - h*a.tq;
        const auto *tile = reinterpret_cast<const uint32_t*>(
            a.q + (size_t(h)*(a.nq*8) + row/16)*Q16_BYTES);
        int quad = (row & 7)*4;
        int high = (row >> 3) & 1;
#pragma unroll
        for (int j=0; j<4; ++j)
            q.q[2*j+r] = tile[high*128 + j*32 + quad + (lane & 3)];
        if ((lane & 1) == r) q.sf = tile[256 + quad + high + (lane & 2)];
    }
    return q;
}

// Bound the gate of the existing FP32 implementation, including its
// rounded addition. The real-valued ratio alone is insufficient here.
__device__ __forceinline__ float gate_floor(float lower, float shifted) {
    if (!(lower >= 0x1p-70f && lower < 0x1p36f)) return -1.f;
    float s = exp2f(shifted);
    if (!(s >= 0.f && s < lower)) return -1.f;
    float binade = __uint_as_float(__float_as_uint(lower) & 0x7f800000u);
    if (s < binade*0x1p-24f) return 1.f;
    // For m >= lower and d = RN(m+s), (d-m)/d <= (d-m)/m
    // <= (1+u)*s/lower+u, where u=2^-24. Round this error upward.
    // The final RN subtraction bounds RN(m/d) by monotonicity.
    float hi = __fmaf_ru(1.f+0x1p-23f, __fdiv_ru(s,lower), 0x1p-24f);
    return __fsub_rn(1.f,hi);
}

__device__ __forceinline__ bool changed(float x, float lower) {
    return !isfinite(x) || __bfloat16_as_ushort(__float2bfloat16_rn(x)) !=
        __bfloat16_as_ushort(__float2bfloat16_rn(lower*x));
}

__device__ __forceinline__ void enqueue(const Bucket &bucket, int lane, int row, bool retry) {
    // All lanes participate, even for the short last tile.
    unsigned mask = __ballot_sync(ACTIVE, retry && !(lane & 3));
    if (mask) {
        int start = 0;
        if (!lane) start = atomicAdd(bucket.count, __popc(mask));
        start = __shfl_sync(ACTIVE, start, 0);
        if (mask & (1u << lane))
            bucket.rows[start + __popc(mask & ((1u << lane)-1))] = row;
    }
}

#define SAGE3_ROWS 1
#define GROUPED 1
#define COMPACT 0
#define WIDE 0
#define EDGE 0
#include "probability.cuh"
#include "video.cuh"

#if !defined(SAGE3_LAYOUT) && !defined(SAGE3_GROUPED_TAIL)
static_assert(sizeof(WsDenseScratch<12,3>)==55680);
extern "C" __global__ void __launch_bounds__(512,1) grouped_sink(DenseArgs args) {
    full4_dense_core<12,3,160>(args);
}

// Without a sink, only the usual quantized PV normalizer is needed.
extern "C" __global__ void __launch_bounds__(512,1) grouped_no_sink(DenseArgs args) {
    full4_dense_core<12,3,160,SinkMode::absent>(args);
}

// Each sample covers the first (diagonal) key chunk of one 192-row tile.
// The launch-wide and optional per-head counters stay on the replay stream.
extern "C" __global__ void __launch_bounds__(512,1) probe_sink(DenseArgs args, int *votes) {
    full4_dense_core<12,3,160,SinkMode::probe>(args, votes);
}

// Only a cost estimate. Never decides whether a particular row is safe.
// Large sink weights predict too many retries. If almost all warps can
// already stop after one key chunk, the original adaptive path is cheaper.
__device__ __forceinline__ bool use_selective(const DenseArgs &a, const int *votes) {
    // Budget 24/256 of the sampled rows for replay, leaving room for
    // partially filled tiles. Both decisions are recomputed on device.
    return a.selective != 0 && votes[1] <= 4*TILE*a.h*SELECT_LIMIT && votes[0]*2 <= 4*12*a.h;
}

__device__ __forceinline__ bool use_adaptive(const int *votes, int heads) {
    return *votes * 25 > 2 * (4 * 12 * heads);  // over 8% of the sampled warps
}

// Intermediate pilot averages may hide both weak and strong sinks.
// Use the mixed loop only in that regime. All tests are on device.
__device__ __forceinline__ bool use_mixed(const DenseArgs &a, const int *votes) {
    return a.selective == HEAD_RISK && votes[1] > 4*TILE*a.h*SELECT_LIMIT
           && votes[1] < 4*TILE*a.h*224
           && votes[0]*2 <= 4*12*a.h;
}

extern "C" __global__ void __launch_bounds__(512,1) full_sink(DenseArgs args, const int *votes) {
    if (!use_mixed(args, votes) && !use_selective(args, votes) && !use_adaptive(votes, args.h))
        full4_dense_core<12,3,160>(args);
}

extern "C" __global__ void __launch_bounds__(512,1) adaptive_sink(DenseArgs args, const int *votes) {
    if (!use_mixed(args, votes) && !use_selective(args, votes) && use_adaptive(votes, args.h))
        full4_dense_core<12,3,160,SinkMode::adaptive>(args);
}

// Only one of full, adaptive, selective and mixed owns the first pass.
extern "C" __global__ void __launch_bounds__(512,1) mixed_sink(DenseArgs args, int *work) {
    if (use_mixed(args, work))
        full4_dense_core<12,3,160,SinkMode::mixed>(args, work + 2);
}

// The second grid is sized at capture time. Empty work groups return
// before initializing their shared-memory pipeline.
extern "C" __global__ void __launch_bounds__(512,1) select_sink(DenseArgs args, int *work) {
    if (use_selective(args, work))
        full4_dense_core<12,3,160,SinkMode::select>(args, work + 2);
}

extern "C" __global__ void __launch_bounds__(512,1) repair_sink(DenseArgs args, int *work) {
    if (use_selective(args, work) || use_mixed(args, work))
        full4_dense_core<12,3,160,SinkMode::repair>(args, work + 2);
}
#endif
}
