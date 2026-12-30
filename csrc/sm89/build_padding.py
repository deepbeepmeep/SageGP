# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0.
"""Build the Sage2 CUDA padding kernels. Same pinned headers as build.py, plus the SM120 precise P.V schedule."""
import argparse
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE / 'build.py'))


def compact_loads(source):
    # The input and the pipelined next tile use the original shared layout.
    # Compact banks guarantee at least two whole repeated tiles, so they
    # never enter the dense final-two-tiles epilogue.
    for marker, tile, value in (('  // load K with predicate', '0', False),
                                ('  // load K with predicate', '0', True),
                                ('    // load K without predicate', 'iter', False),
                                ('    // load K without predicate', 'iter', True)):
        name, axis = ('V', 'd') if value else ('K', 'seq')
        low = name.lower()
        call = 'load_fp8_V_global_to_share<' if value else 'load_global_to_share<'
        start = source.index(call, source.index(marker))
        end = source.index(';', start) + 1
        assert f'&{name}_lane_base_ptr' in source[start:end]
        source = (source[:start] + f'if constexpr (compact) load_compact<head_dim, {str(value).lower()}, K_GRAN == QuantGranularity::kPerThread>('
                  f'{name} + batch_id * stride_bz_{low} + (head_id / num_kv_groups) * stride_h_{low}, '
                  f'stride_{axis}_{low}, {tile}, capacity, smem_{name});\n    else ' + source[start:])
    return source


def headers(work):
    (work / 'qattn').mkdir()
    replace = BASE['PRECISE']['replace_once']
    for name in BASE['HEADERS']:
        source = subprocess.check_output(['git', '-C', str(BASE['ROOT']), 'show',
                                          f"{BASE['SM120']['REVISION']}:csrc/{name}"]).decode().replace('\r\n', '\n')
        source = source.replace('#include <torch/extension.h>', '#include <type_traits>\n#include <cstdint>')
        if name.endswith('cuda_sm89.cuh'):
            source = replace(source, '#include "attn_utils.cuh"', '#include "attn_utils.cuh"\n#include "pv_stages.cuh"\n#include "compact.cuh"')
            source = replace(source, 'bool use_pv_fp16_accu=false>', 'bool use_pv_fp16_accu, bool compact>')
            source = replace(source, '__global__ void qk_int', '__device__ __forceinline__ void qk_int')
            source = replace(source, 'float sm_scale)\n{', 'float sm_scale, uint32_t live, bool repeated, uint32_t capacity)\n{')
            # A warp handles 16 queries to bound registers, while the packer
            # still shares a scale across 32 rows and pads to 128.
            source = replace(source, 'gridDim.x * num_warps_q;', 'div_ceil(qo_len, 128U) * 4;', 2)
            source = replace(source, 'bx * num_warps_q + get_warp_idx_q<num_warps_q, num_warps_k>();',
                             '(bx * num_warps_q + get_warp_idx_q<num_warps_q, num_warps_k>()) / 2;')
            source = replace(source, 'bx * (num_warps_q * 8) + get_warp_idx_q<num_warps_q, num_warps_k>() * 8 + lane_id / 4;',
                             '(bx * num_warps_q + get_warp_idx_q<num_warps_q, num_warps_k>()) / 2 * 8 + lane_id / 4;')
            start = source.index('  const uint32_t num_iterations =')
            end = source.index('  // load Q with predicate', start)
            # kv_len is the logical count and the original scale pitch.
            # Compact K and V use their own physical strides.
            source = source[:start] + """
  const uint32_t visible = repeated ? kv_len : live;
  const uint32_t body = div_ceil(live, CTA_K);
  const uint32_t copies = repeated && kv_len % CTA_K == 0 ? kv_len / CTA_K - body : 0;
  const uint32_t num_iterations = copies >= 2 ? body + 2 : div_ceil(visible, CTA_K);

""" + source[end:]
            source = replace(source, '    apply_out_of_bound_mask<num_tiles_q, num_tiles_k>(K_idx_lane_base, RS_f32, kv_len);',
                             '    apply_out_of_bound_mask<num_tiles_q, num_tiles_k>(K_idx_lane_base, RS_f32, visible);')
            source = replace(source, 'compute_fp8_sv_inst_buf_fp16_accu<', 'wgp_pv<true, ', 3)
            start = source.index('  // second last iter')
            end = source.index('  // TODO: thread block sync mdo', start)
            source = source[:start] + '  if (compact || copies >= 2) {\n#include "repeated.cuh"\n  } else {\n' + source[start:end] + '  }\n' + source[end:]
            source = compact_loads(source)
        (work / name).write_text(source, encoding='utf-8')
    shutil.copy(HERE.parent / 'sm120/precise/pv_stages.cuh', work / 'qattn')
    shutil.copy(HERE / 'repeated.cuh', work / 'qattn')
    shutil.copy(HERE / 'compact.cuh', work / 'qattn')
    shutil.copy(HERE / 'padding.cu', work)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nvcc', default='nvcc')
    parser.add_argument('--ccbin')
    parser.add_argument('--output', type=Path, default=BASE['CUBINS'] / 'padding.fatbin')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        headers(work)
        command = [args.nvcc, '--fatbin', '-O3', '--use_fast_math', '-std=c++17', '-Xptxas=-v']
        if args.ccbin:
            command += ['-ccbin', args.ccbin]
        # Hopper uses _qattn_sm90. Data-center Blackwell uses csrc/sm100.
        for arch in ('89', '120'):
            command.append(f'-gencode=arch=compute_{arch},code=sm_{arch}')
        subprocess.run([*command, str(work / 'padding.cu'), '-o', str(work / 'padding.fatbin')], cwd=work, check=True)
        shutil.copy(work / 'padding.fatbin', args.output)
