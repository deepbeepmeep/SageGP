// Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
// The first fully repeated K/V tile is already in flight. Its 64 scores
// are equal within each query, including with per-thread quantization.
// Preserve the original mixed tile, key centering and every rounding point.
// A log-count score bias would change both the FP8 probabilities and the
// running maximum. Instead count the contribution *after* the FP8 product.
cp_async::wait_group<0>();
__syncthreads();
int32_t dot[num_tiles_q][1][8];
compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, 1, num_tiles_qk_inner, swizzle_mode_QK,
               QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(smem_Q, smem_K, dot, Q_smem_offset_mma, K_smem_offset_mma);

// Sage2 applies the K scale before the softmax scale on its last two tiles.
// Use one representative for each of the two rounding orders.
#pragma unroll 1
for (int phase = int(copies == 2); phase < 2; ++phase) {
  const int count = phase ? 2 : copies - 2;
  uint32_t packed[num_tiles_q][2][4];
  float rescale[num_tiles_q][2];
  #pragma unroll
  for (int i = 0; i < num_tiles_q; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      float score = __int2float_rz(dot[i][0][2*j]);
      if (phase) score *= dequant_scale;
      const float scale = phase ? original_sm_scale : sm_scale;
      const float prev = m[i][j];
      const float high = max(prev, fmaf(score, scale, -S_FP8_OFFSET));
      const float alpha = math::ptx_exp2(prev - high);
      const float p = math::ptx_exp2(fmaf(score, scale, -high));
      m[i][j] = high;
      // Four fragments per lane. Reproduce the FP32 additions in order.
      const float row_sum = __fadd_rn(__fadd_rn(p + p, p), p);
      d[i][j] = fmaf(d[i][j], alpha, row_sum);
      for (int n = 1; n < count * 4; ++n) d[i][j] += row_sum;
      rescale[i][j] = alpha;
      float pair[] = {p, p};
      uint32_t code;
      floatx4_to_e4m3x4(&code, pair, pair);
      packed[i][0][j] = packed[i][0][j+2] = packed[i][1][j] = packed[i][1][j+2] = code;
    }
  }
  #pragma unroll
  for (int f = 0; f < num_tiles_v; ++f) {
    uint32_t value[4], acc[num_tiles_q][4];
    // Both halves of this V tile are identical.
    smem_V.ldmatrix_m8n8x4(wgp_v_offset<swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V>(f, 0), value);
    wgp_pv_products<num_tiles_q>(acc, packed, value, 0);
    wgp_pv_products<num_tiles_q>(acc, packed, value, 1);
    #pragma unroll
    for (int i = 0; i < num_tiles_q; ++i) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float pair[2];
        unpack_half2_from_uint32_to_float(pair, acc[i][c]);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          float &x = RO[i][f][2*c+j];
          // The dense kernel contracts the first addition with the rescale.
          x = fmaf(x, rescale[i][c%2], pair[j]);
        }
      }
    }
    for (int n = 1; n < count; ++n) wgp_pv_add<num_tiles_q, num_tiles_v>(RO, acc, f);
  }
}
__syncthreads();
