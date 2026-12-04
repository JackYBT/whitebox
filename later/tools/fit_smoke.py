#!/usr/bin/env python3
"""Exercise the real fitting programs on a fixed 1,024-row subset."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from build import ROOT, limits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, default=ROOT / "build-fit-smoke")
    args = parser.parse_args()
    limits()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binaries = args.build_dir.resolve() / "bin"
    prefix = ROOT / "data/smoke/corpus"
    runs = [
        ("w10", [str(binaries / "train_tables_r4"), "0x139545d01beb", "pquiet", "0.50", "2", str(output / "weights.bin"), "0", "2", str(prefix)], ROOT),
        ("pairs", [str(binaries / "fit_pairs"), "2", "0", "1e-10", "2", str(output / "pairs"), str(prefix), "champ"], ROOT / "fitting/pairs"),
    ]
    for name, command, cwd in runs:
        with (output / (name + ".log")).open("w") as stream:
            subprocess.run(command, cwd=cwd, env={**os.environ, "FIT_THREADS": "4"}, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if (output / "weights.bin").stat().st_size != 277784:
        raise ValueError("Unexpected w10 fit dimension")
    if not (output / "pairs.h").exists() or not (output / "pairs.w").exists():
        raise ValueError("Pair fitter produced no output")
    result = {"rows": 1024, "iterations": 2, "w10_fit_dimensions": 34721, "w10_output_bytes": 277784, "pair_scheme": 2, "pass": True, "scope": "fitting pipeline smoke only; not the final trained coefficients"}
    (output / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
