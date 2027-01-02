# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0.
"""Build the direct SM120/121 repeated-tail entry with fused query packing."""

import argparse
import runpy
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADERS = runpy.run_path(str(HERE.parents[1] / "sm89/build_padding.py"))["headers"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_120a", "sm_121a", "sm_89"), required=True)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--ccbin")
    args = parser.parse_args()
    dst = HERE.parents[2] / "sagegp/sm120/cubins" / ("repeated_fused_" + args.arch.replace("_", "") + ".cubin")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        HEADERS(work)
        path = work / "qattn/qk_int_sv_f8_cuda_sm89.cuh"
        code = path.read_text(encoding="utf-8")
        start = code.index("  // load Q with predicate")
        end = code.index("  // for num_tiles_qk_inner", start)
        code = code[:start] + (HERE / "query.cuh").read_text(encoding="utf-8") + code[end:]
        code = code.replace("  float q_scale = Q_scale[q_scale_idx];", "")
        path.write_text(code, encoding="utf-8")
        cmd = [args.nvcc, "--cubin", "-arch=" + args.arch, "-O3", "--use_fast_math", "-std=c++17", "-Xptxas=-v"]
        if args.arch == "sm_89":
            dst = HERE.parents[2] / "sagegp/sm89/cubins/repeated_thread.fatbin"
            cmd = [
                args.nvcc,
                "--fatbin",
                "-DSAGEGP_THREAD",
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "-Xptxas=-v",
                "-gencode=arch=compute_89,code=sm_89",
                "-gencode=arch=compute_120,code=sm_120",
            ]
        if args.ccbin:
            cmd += ["-ccbin", args.ccbin]
        subprocess.run([*cmd, "-I", temp, str(HERE / "repeated.cu"), "-o", str(dst)], cwd=work, check=True)
