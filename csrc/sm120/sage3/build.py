# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Build Sage3 GP images from the source distribution using CUDA 13.1 (SM120a or SM121a)."""
from pathlib import Path
import argparse
import subprocess

HERE = Path(__file__).resolve().parent


def build(arch, unit):
    directory = HERE.parents[2] / "sagegp" / "sm120" / "cubins" / "sage3"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{unit}_{arch.replace('_', '')}.cubin"
    subprocess.run(["nvcc", "-std=c++17", "-O3", "--cubin", "-arch=" + arch, str(HERE / (unit + ".cu")), "-o", str(output)],
                   cwd=HERE, check=True)


UNITS = ("packing", "dense", "grouped", "length_pack", "layouts", "bucket", "sink", "waves", "parts", "prefix_pack", "repeat", "valid_grouped", "grouped_tail", "direct", "condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_120a", "sm_121a"), default="sm_120a")
    parser.add_argument("units", nargs="*")
    args = parser.parse_args()
    for unit in args.units or UNITS:
        if unit not in UNITS:
            parser.error("Unknown translation unit")
        build(args.arch, unit)
