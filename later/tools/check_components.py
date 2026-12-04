#!/usr/bin/env python3
"""Independently reconstruct F from its w10, pair and AClean ingredients."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from build import ROOT, materialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build-components")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    direct, composed = out / "direct", out / "composed"
    materialize("F", direct, brand=False)
    materialize("w10", composed, brand=False)
    header = ROOT / "fitting/stack/fits/d1_champ_sc2.h"
    scaled = out / "pairs70.h"
    old = "#define PAIRS_SCALE_PCT 100"
    text = header.read_text()
    assert text.count(old) == 1
    scaled.write_text(text.replace(old, "#define PAIRS_SCALE_PCT 70"))
    subprocess.run([sys.executable, str(ROOT / "fitting/stack/tools/patch_pairs.py"), str(composed / "src"), str(scaled)], check=True, capture_output=True)
    process = subprocess.run([sys.executable, str(ROOT / "fitting/stack/tools/patch_aclean.py"), str(composed)], capture_output=True, text=True)
    if process.returncode:
        print(process.stdout + process.stderr)
        raise RuntimeError("AClean composition failed")
    paths = sorted(p.relative_to(direct) for p in (direct / "src").rglob("*") if p.is_file())
    if paths != sorted(p.relative_to(composed) for p in (composed / "src").rglob("*") if p.is_file()):
        raise ValueError("Component source file list differs")
    for rel in paths:
        if (direct / rel).read_bytes() != (composed / rel).read_bytes():
            raise ValueError("Component source mismatch: " + str(rel))
    # Regenerate the exact AClean parameter header from its committed JSON.
    tp_dir = out / "aclean-parameters"
    tp_dir.mkdir()
    parameters = json.loads((ROOT / "fitting/aclean/spsa/AClean.json").read_text())
    values = tp_dir / "VALUES.json"
    values.write_text(json.dumps({key: int(round(value)) for key, value in parameters.items()}))
    subprocess.run([sys.executable, str(ROOT / "fitting/aclean/tools/gen_tp.py"), str(ROOT / "fitting/aclean/params.json"), str(tp_dir), "baked", str(values)], check=True, capture_output=True)
    if (tp_dir / "tp.h").read_bytes() != (direct / "src/tp.h").read_bytes():
        raise ValueError("AClean parameter header mismatch")
    result = {"check": "F = w10 + w8-fit piece pairs at 70 percent + AClean", "source_files_equal": len(paths), "pair_header_sha256": hashlib.sha256((composed / "src/pairs_table.h").read_bytes()).hexdigest(), "aclean_header_sha256": hashlib.sha256((tp_dir / "tp.h").read_bytes()).hexdigest(), "pass": True}
    print(json.dumps(result, indent=2))
    (out / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
