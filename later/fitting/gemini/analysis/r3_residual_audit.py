#!/usr/bin/env python3
"""Round-3 Diagnostic:
1. SF19 exact Tempo law (v19_tmp vs u, queens, pawns, |eval|) compared to T3254.
2. Residual of w8_h12z_pquiet_68 vs SF19 across all 32 SF16 subterms & phases.
3. Optimal MG vs EG scale & phase-slope calibration audit.
"""
import os, struct, math, sys
import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "data/unpacked/gemini/corpus_v7"

# Load corpus_v6 meta + sf16 + sf19 + d9 (sample 300k + full val for speed)
print("Loading corpus_v6 binaries...", flush=True)
meta_lines = open(PREFIX + "_meta.tsv").read().splitlines()[1:]
N = len(meta_lines)
s16 = np.memmap(PREFIX + "_sf16.bin", dtype=np.int32, mode="r", shape=(N, 56))
s19 = np.memmap(PREFIX + "_sf19.bin", dtype=np.int32, mode="r", shape=(N, 16))
d9  = np.memmap(PREFIX + "_d9.bin",   dtype=np.int32, mode="r", shape=(N, 6))

# Filter valid rows
valid = (s16[:, 54] == 0) & (s16[:, 49] == 0) & (s19[:, 4] >= 0) & (s19[:, 8] == 1)
idx = np.where(valid)[0]
print(f"Total={N}, valid={len(idx)}", flush=True)

# Parse meta columns for valid rows
is_val = np.zeros(len(idx), dtype=np.uint8)
res_w  = np.zeros(len(idx), dtype=np.float32)
u_arr  = np.zeros(len(idx), dtype=np.int32)
q_arr  = np.zeros(len(idx), dtype=np.int32)
sq_arr = np.zeros(len(idx), dtype=np.uint8)
for k, i in enumerate(idx):
    parts = meta_lines[i].split()
    is_val[k] = int(parts[2])
    res_w[k]  = float(parts[3])
    sq_arr[k] = int(parts[5])
    u_arr[k]  = int(parts[6])
    q_arr[k]  = int(parts[7])

r16 = np.array(s16[idx])
r19 = np.array(s19[idx])
rd9 = np.array(d9[idx])

# 1. SF19 TEMPO AUDIT
# r19[:, 3] = SF19 static eval (STM POV), r19[:, 12] = SF19 static eval with flipped STM (other POV)
# So 0.5*(r19[:,3] + r19[:,12]) = SF19 exact side-to-move tempo in SF19 internal units!
# Convert SF19 internal units to SF16 internal units using phase-dependent k19/k16 ratio!
v19_tmp = 0.5 * (r19[:, 3].astype(np.float64) + r19[:, 12].astype(np.float64))
v19_sym_stm = 0.5 * (r19[:, 3].astype(np.float64) - r19[:, 12].astype(np.float64))
ph = np.clip(u_arr / 24.0, 0.0, 1.0)
k16_ph = 0.00440 - 0.00260 * ph
k19_ph = 0.00330 - 0.00130 * ph
# Equivalent SF16 internal-unit tempo: tmp_sf16_equiv = v19_tmp * (k19_ph / k16_ph)
tmp_sf16_eq = v19_tmp * (k19_ph / k16_ph)
t3254 = np.minimum(32 + u_arr, 54)

# Strictly quiet filter (super_quiet==1, close position |v19_sym|<=300, |v19_tmp|<=120)
quiet_m = (sq_arr == 1) & (np.abs(v19_sym_stm) <= 300) & (v19_tmp >= -20) & (v19_tmp <= 120)
print(f"\n=== 1. SF19 EXACT TEMPO AUDIT (strictly quiet close positions, N={quiet_m.sum()}) ===")
print(f"{'Bucket':26s} {'N':>7s} {'v19_tmp(med)':>12s} {'v19_tmp(mean)':>13s} {'SF16_eq(med)':>12s} {'SF16_eq(mean)':>13s} {'T3254':>7s} {'Ratio':>7s}")
buckets = [
    ("Opening (Q=2, u>16)",        (q_arr == 2) & (u_arr > 16)),
    ("Early MG (Q=2, 12<u<=16)",   (q_arr == 2) & (u_arr > 12) & (u_arr <= 16)),
    ("Late MG (Q=2, u<=12)",       (q_arr == 2) & (u_arr <= 12)),
    ("1 Queen (Q=1, u>10)",        (q_arr == 1) & (u_arr > 10)),
    ("1 Queen (Q=1, u<=10)",       (q_arr == 1) & (u_arr <= 10)),
    ("Q-less Mid (Q=0, u>=8)",     (q_arr == 0) & (u_arr >= 8)),
    ("Q-less Late (Q=0, 4<=u<8)",  (q_arr == 0) & (u_arr >= 4) & (u_arr < 8)),
    ("Endgame (Q=0, 1<=u<4)",      (q_arr == 0) & (u_arr >= 1) & (u_arr < 4)),
    ("Pawn EG (Q=0, u==0)",        (q_arr == 0) & (u_arr == 0)),
]
for name, bm in buckets:
    m = quiet_m & bm
    if m.sum() < 50: continue
    print(f"{name:26s} {m.sum():7d} {np.median(v19_tmp[m]):12.2f} {np.mean(v19_tmp[m]):13.2f} "
          f"{np.median(tmp_sf16_eq[m]):12.2f} {np.mean(tmp_sf16_eq[m]):13.2f} {np.mean(t3254[m]):7.2f} {np.median(tmp_sf16_eq[m])/np.mean(t3254[m]):7.3f}")

# Check ALL positions (not just sq==1, using |v19_tmp|<=100) AND by |eval|
print("\n--- SF19 Tempo by Queen count & fine u (quiet_m) ---")
for qv in [2, 1, 0]:
    for ulo, uhi in [(0,0), (1,3), (4,7), (8,11), (12,15), (16,19), (20,24)]:
        m = quiet_m & (q_arr == qv) & (u_arr >= ulo) & (u_arr <= uhi)
        if m.sum() < 200: continue
        print(f"  Q={qv} u=[{ulo:2d},{uhi:2d}] n={m.sum():6d}: v19_med={np.median(v19_tmp[m]):5.1f} sf16eq_med={np.median(tmp_sf16_eq[m]):5.1f} sf16eq_mean={np.mean(tmp_sf16_eq[m]):5.1f} (T3254={np.mean(t3254[m]):4.1f})")

# 2. SF16 SUBTERMS CORRELATION WITH SF19 RESIDUAL (on val_d9)
print("\n=== 2. SF16 SUBTERM AUDIT (r16[0..31] vs SF19-SF16 residual on val_d9) ===")
# Check what r16[0..55] holds!
val_m = (is_val == 1) & (rd9[:, 0] != 0)
sign = np.where(r16[:, 47] == 0, 1.0, -1.0)
v16_nt = sign * r16[:, 52].astype(np.float64)
v19_sym = sign * 0.5 * (r19[:, 3].astype(np.float64) - r19[:, 12].astype(np.float64))
v19_eq = v19_sym * (k19_ph / k16_ph)
resid = np.clip(v19_eq - v16_nt, -400, 400)
r50f = (200.0 - r16[:, 48]) / 214.0
ph16 = r16[:, 37] / 128.0
sf16 = r16[:, 36] / 64.0
print(f"Val d9 N={val_m.sum()}, mean|resid|={np.mean(np.abs(resid[val_m])):.1f}, std(resid)={np.std(resid[val_m]):.1f}")
# Print summary stats of each of the 32 terms (MG = even, EG = odd? Let's check!)
for t in range(32):
    col = r16[val_m, t].astype(np.float64)
    if np.std(col) < 1e-6: continue
    # Check corr with resid (note: terms are white POV? Let's check sign!)
    c_raw = np.corrcoef(col, resid[val_m])[0, 1]
    c_sgn = np.corrcoef(col * sign[val_m], resid[val_m])[0, 1]
    c_v16 = np.corrcoef(col, v16_nt[val_m])[0, 1]
    print(f"  r16[{t:2d}]: std={np.std(col):7.1f}  corr(v16)={c_v16:+.3f}  corr(resid)={c_raw:+.3f}  corr(sgn*t,resid)={c_sgn:+.3f}")
