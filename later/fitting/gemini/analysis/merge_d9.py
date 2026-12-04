"""Merge Modal depth-9 SF19+WDL+T3254 labels into analysis/corpus_d9.bin and print baseline diagnostics."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    fens = (HERE / "corpus.fens").read_text().splitlines()
    N = len(fens)
    # Columns: [has_d9, sf19_d9_cp_w, sf19_d9_win_w, sf19_d9_draw, sf19_d9_loss_w, t3254_d9_cp_w]
    d9 = np.zeros((N, 6), dtype=np.int32)
    n_rows = 0
    for p in sorted((HERE / "d8_parts").glob("d9-*.json")):
        obj = json.loads(p.read_text())
        for idx, cp19, w, dr, lo, cp16 in obj["rows"]:
            d9[idx] = (1, cp19, w, dr, lo, cp16)
            n_rows += 1
    d9.tofile(HERE / "corpus_d9.bin")
    print(f"Merged {n_rows} depth-9 rows -> analysis/corpus_d9.bin", flush=True)

    # Quick diagnostic on White-POV scores & WDL calibration
    s16 = np.fromfile(HERE / "corpus_sf16.bin", dtype=np.int32).reshape(-1, 56)
    s19 = np.fromfile(HERE / "corpus_sf19.bin", dtype=np.int32).reshape(-1, 16)
    meta = (HERE / "corpus_meta.tsv").read_text().splitlines()[1:]
    is_val = np.array([int(l.split("\t")[2]) for l in meta], dtype=np.int8)
    res_w = np.array([float(l.split("\t")[3]) for l in meta], dtype=np.float64)

    sign = np.where(s16[:, 47] == 0, 1.0, -1.0)
    v16_nt_w = sign * s16[:, 52].astype(np.float64)
    v16_t_w = sign * s16[:, 53].astype(np.float64)
    v19_w = sign * s19[:, 3].astype(np.float64)
    v19_sym_w = sign * 0.5 * (s19[:, 3].astype(np.float64) - s19[:, 12].astype(np.float64))
    v19_tmp = 0.5 * (s19[:, 3].astype(np.float64) + s19[:, 12].astype(np.float64))

    m = (d9[:, 0] == 1) & (is_val == 1)
    e19_d9 = (d9[m, 2] + 0.5 * d9[m, 3]) / 1000.0
    cp19_d9 = np.clip(d9[m, 1], -1500, 1500).astype(np.float64)
    cp16_d9 = np.clip(d9[m, 5], -1500, 1500).astype(np.float64)

    # Find optimal sigmoid scale k for v16_nt_w -> e19_d9 on val
    best_k, best_ll = 0.004, 999.0
    for k in np.linspace(0.0020, 0.0080, 61):
        p = 1.0 / (1.0 + np.exp(-np.clip(k * v16_nt_w[m], -20, 20)))
        ll = -np.mean(e19_d9 * np.log(p + 1e-12) + (1 - e19_d9) * np.log(1 - p + 1e-12))
        if ll < best_ll:
            best_ll, best_k = ll, k
    # Entropy floor of e19_d9
    ent = -np.mean(e19_d9 * np.log(e19_d9 + 1e-12) + (1 - e19_d9) * np.log(1 - e19_d9 + 1e-12))
    # Also check SF19 static vs SF19 d9
    best_k19, best_ll19 = 0.004, 999.0
    for k in np.linspace(0.0015, 0.0060, 46):
        p = 1.0 / (1.0 + np.exp(-np.clip(k * v19_sym_w[m], -20, 20)))
        ll = -np.mean(e19_d9 * np.log(p + 1e-12) + (1 - e19_d9) * np.log(1 - p + 1e-12))
        if ll < best_ll19:
            best_ll19, best_k19 = ll, k
    # Also check T3254 depth-9 search vs SF19 d9
    best_kd9, best_lld9 = 0.004, 999.0
    for k in np.linspace(0.0020, 0.0080, 61):
        p = 1.0 / (1.0 + np.exp(-np.clip(k * cp16_d9, -20, 20)))
        ll = -np.mean(e19_d9 * np.log(p + 1e-12) + (1 - e19_d9) * np.log(1 - p + 1e-12))
        if ll < best_lld9:
            best_lld9, best_kd9 = ll, k

    print(f"=== HOLDOUT VAL DEPTH-9 BENCHMARK (N={m.sum()}) ===")
    print(f"Target entropy floor (SF19_d9 WDL):    {ent:.6f}")
    print(f"SF16 classical static (no-tempo):      KL={best_ll - ent:.6f} (LL={best_ll:.6f}, k={best_k:.5f}), r(cp19_d9)={np.corrcoef(v16_nt_w[m], cp19_d9)[0,1]:.4f}")
    print(f"T3254 depth-9 search:                  KL={best_lld9 - ent:.6f} (LL={best_lld9:.6f}, k={best_kd9:.5f}), r(cp19_d9)={np.corrcoef(cp16_d9, cp19_d9)[0,1]:.4f}")
    print(f"SF19 static (tempo-free):              KL={best_ll19 - ent:.6f} (LL={best_ll19:.6f}, k={best_k19:.5f}), r(cp19_d9)={np.corrcoef(v19_sym_w[m], cp19_d9)[0,1]:.4f}")

    # Close band |v16_nt| <= 250
    mb = m & (np.abs(v16_nt_w) <= 250)
    e19_b = (d9[mb, 2] + 0.5 * d9[mb, 3]) / 1000.0
    cp19_b = np.clip(d9[mb, 1], -1500, 1500).astype(np.float64)
    p16_b = 1.0 / (1.0 + np.exp(-np.clip(best_k * v16_nt_w[mb], -20, 20)))
    p19_b = 1.0 / (1.0 + np.exp(-np.clip(best_k19 * v19_sym_w[mb], -20, 20)))
    ent_b = -np.mean(e19_b * np.log(e19_b + 1e-12) + (1 - e19_b) * np.log(1 - e19_b + 1e-12))
    ll16_b = -np.mean(e19_b * np.log(p16_b + 1e-12) + (1 - e19_b) * np.log(1 - p16_b + 1e-12))
    ll19_b = -np.mean(e19_b * np.log(p19_b + 1e-12) + (1 - e19_b) * np.log(1 - p19_b + 1e-12))
    print(f"CLOSE BAND |v16|<=250 (N={mb.sum()}):")
    print(f"  SF16 static KL={ll16_b - ent_b:.6f}, r(cp19_d9)={np.corrcoef(v16_nt_w[mb], cp19_b)[0,1]:.4f}, r(game_Z)={np.corrcoef(v16_nt_w[mb], res_w[mb])[0,1]:.4f}")
    print(f"  SF19 static KL={ll19_b - ent_b:.6f}, r(cp19_d9)={np.corrcoef(v19_sym_w[mb], cp19_b)[0,1]:.4f}, r(game_Z)={np.corrcoef(v19_sym_w[mb], res_w[mb])[0,1]:.4f}")


if __name__ == "__main__":
    main()
