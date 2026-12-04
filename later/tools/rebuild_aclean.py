#!/usr/bin/env python3
"""Derive AClean from the recorded A/C terminal states and disclosed default resets."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESET = {"StmHang", "StmPawnThreat", "ImbMg", "ImbEg", "PawnMg", "PawnEg", "PiecesMg", "PiecesEg", "MobMg", "KingEg", "PassMg", "PassEg"}


def main() -> None:
    source = ROOT / "fitting/aclean"
    defaults = {row[0]: row[1] for row in json.loads((source / "params.json").read_text())}
    a = json.loads((source / "spsa/A.state.json").read_text())["theta"]
    c = json.loads((source / "spsa/C.state.json").read_text())["theta"]
    derived = {key: float(default) if key in RESET else (a[key] + c[key]) / 2 for key, default in defaults.items()}
    expected = json.loads((source / "spsa/AClean.json").read_text())
    if any(abs(derived[key] - expected[key]) > 1e-12 for key in defaults):
        raise ValueError("AClean does not match the recorded A/C states and selection")
    changed = sum(round(derived[key]) != default for key, default in defaults.items())
    if changed != 26:
        raise ValueError("Unexpected changed-constant count")
    print(json.dumps({"pass": True, "source_chains": ["A", "C"], "default_resets": sorted(RESET), "changed_integer_constants": changed}, indent=2))


if __name__ == "__main__":
    main()
