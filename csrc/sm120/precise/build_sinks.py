# Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Share Sage2's sink correction across CC 8.x, 9.0 and the compatibility test host."""

import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ccbin")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    cmd = [args.nvcc, "--fatbin", "-std=c++17", "-O3"]
    if args.ccbin:
        cmd += ["-ccbin", args.ccbin]
    for arch in ("80", "86", "89", "90", "120"):
        cmd.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    dst = HERE.parents[2] / "sagegp/sm89/cubins/sink.fatbin"
    subprocess.run([*cmd, str(HERE.parent / "sage3/sink.cu"), "-o", str(dst)], check=True)
