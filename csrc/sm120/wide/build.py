"""Build mixed or all-INT8 wide-head specializations from the pinned SageAttention headers.

python build.py [/path/to/SageAttention] [--owned | --ranked] [--arch sm_120a | sm_121a | portable] [--ccbin /path/to/compiler]
The headers are read from this repository's git history at the revision of ../build.py, by default.
"""
import argparse
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build.py"))


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected pinned header around {old!r}")
    return source.replace(old, new)


def patch_forward(header, ranked=False):
    header = header.split("torch::Tensor qk_int8_sv_f16_accum_f32_attn")[0]
    header = replace_once(header, '#include "../stream.cuh"', "")
    header = replace_once(header, '#include "attn_utils.cuh"',
                          '#include "attn_utils.cuh"\n#include "compact_scores.cuh"\n#include "online_softmax.cuh"')
    header = replace_once(header, "bool fuse_v_mean=false>", "bool fuse_v_mean=false, bool compact=false>")
    header = replace_once(header, "__global__ void qk_int", "__device__ __forceinline__ void qk_int")
    header = replace_once(header, "(head_dim / MMA_QK_K)", "((compact ? 128 : head_dim) / MMA_QK_K)")
    header = replace_once(header, "? (head_dim) : (head_dim / 2)", "? (compact ? 128 : head_dim) : (head_dim / 2)")
    if ranked:
        # Q aliases its own output rows until all query loads complete.
        header = header.replace("__restrict__ Q,", "Q,").replace("__restrict__ O,", "O,")
    if not ranked:
        marker = "  // for num_tiles_qk_inner = 1"
        header = replace_once(header, marker, """  uint32_t query_scales[num_tiles_q];
      if constexpr (compact) load_query_scales<num_warps_q,num_warps_k,num_tiles_q>(smem_Q,query_scales);
    """ + marker)
        call = ("compute_int_qk<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_qk_inner, "
                "swizzle_mode_QK, QK_SMEM_STRIDE / PACK_SIZE_QK, DTypeQK>(\n"
                "        smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);")
        if header.count(call) != 3:
            raise RuntimeError("Unexpected number of score products")
        mixed = call.replace("compute_int_qk", "mixed_qk").replace("K_smem_offset_mma);", "K_smem_offset_mma,query_scales);")
        header = header.replace(call, "if constexpr (compact) " + mixed + "\n      else " + call)
        cast = "__int2float_rz(RS[fq][fk][k])"
        header = header.replace(cast, f"(compact ? __int_as_float(RS[fq][fk][k]) : {cast})")
    header = header.replace("update_mdo<", "dense_update<")
    marker = "  normalize_d<num_tiles_q, num_tiles_v, DenominatorAccumUnit>(RO, m, d);"
    return replace_once(header, marker, marker + "\n" + """  const float* value_scale=reinterpret_cast<float*>(V_mean)+head_id*head_dim;
  #pragma unroll
  for(int col=0;col<num_tiles_v;++col)
    #pragma unroll
    for(int j=0;j<8;++j){
      float scale=value_scale[col*16+(lane_id%4)*2+(j/4)*8+j%2];
      #pragma unroll
      for(int row=0;row<num_tiles_q;++row) RO[row][col][j]*=scale;
    }
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sage_source", type=Path, nargs="?", default=BASE["ROOT"])
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--ccbin")
    parser.add_argument("--ranked", action="store_true")
    parser.add_argument("--owned", action="store_true")
    parser.add_argument("--arch", default="sm_120a", choices=["sm_120a","sm_121a","portable"])
    args = parser.parse_args()
    if args.arch=="portable" and not args.ranked:
        parser.error("Only the all-INT8 score kernel is portable")
    if args.ranked and args.owned:
        parser.error("Choose either all-INT8 or mixed-width scores")
    unit = "ranked" if args.ranked else "owned" if args.owned else "wide"
    image = unit + "_" + args.arch.replace("_","") + ".cubin"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "qattn").mkdir()
        for name in (*BASE["HEADERS"][:-1], "qattn/qk_int_sv_f16_cuda_sm80.cu"):
            header = subprocess.check_output(["git", "-C", str(args.sage_source), "show",
                                              f"{BASE['REVISION']}:csrc/{name}"]).decode()
            header = header.replace("#include <torch/extension.h>", "#include <type_traits>\n#include <cstdint>")
            if name.endswith(".cu"):
                header = patch_forward(header,args.ranked)
                if args.owned:
                    header=header.replace("__restrict__ Q,", "Q,").replace("__restrict__ O,", "O,")
                name = "qattn/wide_attention.cuh"
            (work / name).write_text(header, encoding="utf-8")
        softmax = (HERE.parent / "online_softmax.cuh").read_text()
        softmax = replace_once(softmax, "!half_output && fp8_offset", "!half_output")
        softmax = replace_once(softmax, "- S_FP8_OFFSET", "- (fp8_offset ? S_FP8_OFFSET : 0.f)")
        (work / "qattn/online_softmax.cuh").write_text(softmax, encoding="utf-8")
        shutil.copyfile(HERE / "compact_scores.cuh", work / "qattn/compact_scores.cuh")
        shutil.copyfile(HERE / ("ranked.cu" if args.ranked else "forward.cu"), work / "forward.cu")
        command = [args.nvcc, "--cubin", "-arch="+args.arch, "-O3", "--use_fast_math", "-std=c++17"]
        dst = BASE["CUBINS"] / "wide" / image
        if args.owned:
            command.append("-DWGP_OWNED_QUERY")
        if args.arch=="portable":
            # The compact score tile uses INT8 and FP16. No FP4 header is needed.
            header=work/"qattn/wide_attention.cuh"
            header.write_text(header.read_text().replace('#include "compact_scores.cuh"',""),encoding="utf-8")
            command[1:3]=["--fatbin", *[f"-gencode=arch=compute_{cc},code=sm_{cc}" for cc in (80,86,89,90,120)]]
            dst=HERE.parents[2]/"sagegp/sm89/cubins/ranked.fatbin"
        if args.ccbin:
            command.extend(["-ccbin", args.ccbin])
        subprocess.run([*command, str(work / "forward.cu"), "-o", str(work / image)], cwd=work, check=True)
        shutil.copyfile(work / image, dst)

if __name__ == "__main__":
    main()
