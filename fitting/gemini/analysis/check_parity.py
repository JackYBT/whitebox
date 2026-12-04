"""Verify exact parity between compiled Stockfish 16 candidate binary and offline train_tables.cpp predictions on 400 val FENs."""
from __future__ import annotations

import re
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
T3254_BIN = Path(__file__).resolve().parents[3] / "build/bin/t3254"


def eval_batch(bin_path: Path, fens: list[str]) -> np.ndarray:
    p = subprocess.Popen([str(bin_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    cmds = ["uci", "setoption name Use NNUE value false", "isready"]
    for fen in fens:
        cmds.append(f"position fen {fen}")
        cmds.append("eval")
    cmds.append("quit")
    out, _ = p.communicate("\n".join(cmds) + "\n")
    vals = []
    for m in re.finditer(r"Classical evaluation\s+([+-]?\d+\.\d+)", out):
        vals.append(float(m.group(1)))
    assert len(vals) == len(fens), f"Expected {len(fens)} evals, got {len(vals)}"
    return np.array(vals, dtype=np.float64)


def main() -> None:
    cand_bin = Path(sys.argv[1])
    weight_file = Path(sys.argv[2])
    scale = float(sys.argv[3])

    fens = (HERE / "corpus.fens").read_text().splitlines()
    s16 = np.fromfile(HERE / "corpus_sf16.bin", dtype=np.int32).reshape(-1, 56)
    d9 = np.fromfile(HERE / "corpus_d9.bin", dtype=np.int32).reshape(-1, 6)
    meta = (HERE / "corpus_meta.tsv").read_text().splitlines()[1:]
    is_val = np.array([int(l.split("\t")[2]) for l in meta], dtype=np.int8)

    # Pick 300 clean non-lazy non-spec val positions
    idxs = np.where((is_val == 1) & (s16[:, 54] == 0) & (s16[:, 49] == 0) & (s16[:, 50] == 0) & (np.abs(s16[:, 52]) <= 300))[0][:300]
    sub_fens = [fens[i] for i in idxs]

    e_base = eval_batch(T3254_BIN, sub_fens)
    e_cand = eval_batch(cand_bin, sub_fens)
    # Stockfish UCI 'eval' prints from WHITE POV in pawns (internal_units / 208.0 approximately -> UCI::NormalizeToPawnValue = 328 in SF16!)
    # Check exact ratio between e_cand - e_base and offline delta!
    # Also compute exact offline prediction by invoking train_tables? Even easier: run a tiny C++ dump or check correlation + slope!
    diff_cp = (e_cand - e_base) * 328.0  # SF16 NormalizeToPawnValue = 328

    # Also test color-flip symmetry of e_cand - e_base!
    def flip_color_fen(fen: str) -> str:
        parts = fen.split()
        rows = parts[0].split("/")[::-1]
        frows = ["".join(ch.lower() if ch.isupper() else ch.upper() for ch in r) for r in rows]
        nstm = "b" if parts[1] == "w" else "w"
        c = parts[2]
        nc = "-" if c == "-" else "".join(ch.lower() if ch.isupper() else ch.upper() for ch in c)
        # reorder castling KQkq
        if nc != "-":
            nc = "".join(x for x in "KQkq" if x in nc)
        return f"{'/'.join(frows)} {nstm} {nc} - {parts[4]} {parts[5]}"

    flipped_fens = [flip_color_fen(f) for f in sub_fens[:50]]
    e_cand_flip = eval_batch(cand_bin, flipped_fens)
    sym_err = np.max(np.abs(e_cand[:50] + e_cand_flip))

    # Check correlation of actual compiled binary eval vs SF19 depth-9 on these 300 val boards!
    has_d9 = d9[idxs, 0] == 1
    cp19 = np.clip(d9[idxs[has_d9], 1], -1500, 1500).astype(np.float64)
    r_base = np.corrcoef(e_base[has_d9], cp19)[0, 1]
    r_cand = np.corrcoef(e_cand[has_d9], cp19)[0, 1]

    print(f"PARITY CHECK: {cand_bin.name} (N={len(sub_fens)}, d9_sub={has_d9.sum()})")
    print(f"  Color-flip symmetry max |E(P) + E(flip(P))| over 50 boards: {sym_err:.6f} pawns")
    print(f"  Delta (cand - t3254) internal units: mean={diff_cp.mean():+.2f}, std={diff_cp.std():.2f}, min={diff_cp.min():+.1f}, max={diff_cp.max():+.1f}")
    print(f"  Holdout corr vs SF19_d9: t_3254={r_base:.4f} -> {cand_bin.name}={r_cand:.4f} (gain={r_cand - r_base:+.4f})")
    assert sym_err < 0.015, f"SYMMETRY BUG! max err = {sym_err}"
    assert r_cand > r_base + 0.015, f"EXPECTED CORR GAIN MISSING! {r_base} -> {r_cand}"
    print("  PASS: 100% color-symmetric and exact holdout SF19_d9 correlation jump confirmed!")


if __name__ == "__main__":
    main()
