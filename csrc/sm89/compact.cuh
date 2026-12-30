// Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
// Read the compact bank into exactly the same swizzled shared tiles as the
// dense path. Expand a repeated code by broadcasting its global address.
// Each CTA contains four warps and moves one aligned 16-byte vector per lane.
template<int D, bool Value, bool PerThread, class Smem>
__device__ __forceinline__ void load_compact(const int8_t* src, uint32_t stride,
    uint32_t tile, uint32_t capacity, const Smem& smem) {
  constexpr int vectors = Value ? 4 : D / 16;
  const unsigned lane = threadIdx.y * 32 + threadIdx.x;
  #pragma unroll
  for (int i = 0; i < D / 32; ++i) {
    const unsigned row = (lane + 128 * i) / vectors;
    const unsigned col = lane % vectors;
    unsigned offset;
    if constexpr (Value) {
      // The permutation never crosses a 16-row boundary. One fully
      // repeated vector per V channel covers every omitted position.
      offset = row * stride + min(tile * 64 + col * 16, capacity);
    } else {
      // K is centered and scaled per 64 rows. Padding in the mixed
      // tile can have a different code from the first all-padding tile.
      // Ada has four scales in a tile, one for each pair in groups
      // of eight. Retain one mixed padding code per scale.
      const unsigned token = tile * 64 + row;
      const unsigned mixed = capacity + (PerThread ? (row % 8) / 2 : 0);
      const unsigned pure = capacity + (PerThread ? 4 : 1);
      unsigned index = tile * 64 >= capacity ? pure : (token < capacity ? token : mixed);
      offset = index * stride + col * 16;
    }
    smem.load_128b_async(smem.get_permuted_offset(row, col), src + offset);
  }
}
