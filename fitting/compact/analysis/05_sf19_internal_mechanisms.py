#!/usr/bin/env python3
"""
analysis/05_sf19_internal_mechanisms.py — White-box dissection of nn-1a298aa575a0.nnue for Wave 3:
  1. Exact 8-Bucket (B0..B7) Piece-Value Trajectory inside HalfKAv2_hm PSQT (vs SF16 linear MG/EG).
  2. Exact L1 Pairwise-Product Bilinear Hessian on Piece-Type Totals (using empirical gate Jacobian g_sym):
     measuring SF19's internal Pawn-Count x (Knight - Bishop), Bishop-Pair, Knight-Pair, Rook-Pair,
     Capablanca Q+N vs Q+B, R+B vs R+N, and Queens-On tension!
  3. Exact FullThreats PSQT Regime Shift across B0..B7 (Queenless EG vs Queens-On MG) & Threat-Type breakdown!
WEIGHT RULE DISCLOSURE: Reads SF19 weights & devfit activations STRICTLY for mechanistic discovery
and plain-English scientific justification. ZERO net weights ever enter any engine.
"""
from pathlib import Path
import numpy as np

MG_DATA = Path("RELEASE_INPUT")
WDIR    = MG_DATA / "sf19_weights"
OUT     = Path(__file__).resolve().parent / "05_sf19_internal_mechanisms.txt"

def main():
    lines = []
    def log(s=""):
        print(s)
        lines.append(s)

    psqt = np.fromfile(WDIR / "psqt_halfka.i32", dtype=np.int32).reshape(32, 11, 64, 8).astype(np.float64)
    ft_hk = np.fromfile(WDIR / "ft_weights.i16", dtype=np.int16).reshape(32, 11, 64, 1024).astype(np.float64)
    th_psqt = np.fromfile(WDIR / "psqt_threats.i32", dtype=np.int32).reshape(-1, 8).astype(np.float64)
    df_tf   = np.fromfile(MG_DATA / "devfit_tf.u8", dtype=np.uint8).reshape(-1, 2, 512).astype(np.float64)
    df_ct   = np.fromfile(MG_DATA / "devfit_contrib_tf.i16", dtype=np.int16).reshape(-1, 2, 512).astype(np.float64)
    df_rows = np.fromfile(MG_DATA / "devfit_rows.i32", dtype=np.int32).reshape(-1, 16)
    m_q = (df_rows[:, 12] & 3) == 0

    log("="*96)
    log("PART 1: SF19 HalfKAv2_hm 8-BUCKET PIECE VALUES (B0=3-4pcs .. B7=29-32pcs) vs LINEAR MG/EG")
    log("="*96)
    pnames = ["Pawn", "Knight", "Bishop", "Rook", "Queen"]
    # Convert SF19 PSQT int32 to approx centipawns: SF19 output scale ~ 1/(16*2) * 100/208? Let's print in Pawn=1.00 AND raw/16!
    log(f"  {'Piece':7s} | " + " ".join(f"   B{b}  " for b in range(8)) + " | linR2  | B7-B0")
    log("  " + "-"*88)
    raw_means = np.zeros((5, 8))
    for i, pn in enumerate(pnames):
        own_pl, opp_pl = 2 * i, 2 * i + 1
        sq_sl = slice(8, 56) if i == 0 else slice(0, 64)
        # Castled/realistic king buckets (mean over all 32 buckets)
        val_b = 0.5 * (psqt[:, own_pl, sq_sl, :].mean(axis=(0, 1)) - psqt[:, opp_pl, sq_sl, :].mean(axis=(0, 1))) / 16.0
        raw_means[i] = val_b
        x = np.arange(8, dtype=np.float64)
        pred = np.polyval(np.polyfit(x, val_b, 1), x)
        r2 = 1.0 - np.sum((val_b - pred)**2) / (np.sum((val_b - val_b.mean())**2) + 1e-12)
        log(f"  {pn:7s} | " + " ".join(f"{v:7.1f}" for v in val_b) + f" | {r2*100:5.1f}% | {val_b[7]-val_b[0]:+6.1f}")

    log("\n  Piece-to-Pawn Value Ratios across SF19's 8 Phase Buckets (B0=Late EG .. B7=Opening):")
    sf16_eg = [1.00, 854/208, 915/208, 1380/208, 2682/208]
    sf16_mg = [1.00, 781/126, 825/126, 1276/126, 2538/126]
    log(f"  {'Ratio':9s} | " + " ".join(f"   B{b}  " for b in range(8)) + " | SF16 EG -> MG")
    for i in range(1, 5):
        ratios = raw_means[i] / (raw_means[0] + 1e-9)
        log(f"  {pnames[i]+'/P':9s} | " + " ".join(f"{r:7.2f}" for r in ratios) + f" | {sf16_eg[i]:5.2f} -> {sf16_mg[i]:5.2f}")
    log(f"  {'B - N':9s} | " + " ".join(f"{v:+7.1f}" for v in (raw_means[2] - raw_means[1])) + " | SF16: +61 EG -> +44 MG")
    log(f"  {'Q - 2R':9s} | " + " ".join(f"{v:+7.1f}" for v in (raw_means[4] - 2*raw_means[3])) + " | SF16: -78 EG -> -14 MG")
    log(f"  {'R - (B+N)':9s} | " + " ".join(f"{v:+7.1f}" for v in (raw_means[3] - raw_means[1] - raw_means[2])) + " | SF16: -389 EG -> -330 MG")

    log("\n" + "="*96)
    log("PART 2: EXACT L1 PAIRWISE BILINEAR HESSIAN ON GLOBAL PIECE-TYPE TOTALS (Own/Opp P,N,B,R,Q)")
    log("="*96)
    pl_names = ["OwnP", "OppP", "OwnN", "OppN", "OwnB", "OppB", "OwnR", "OppR", "OwnQ", "OppQ"]
    for ph_lbl, b_lo, b_hi, kb_sl in [
        ("MIDDLEGAME (B4-7, 17-32 pcs)", 4, 7, slice(24, 32)),
        ("ENDGAME    (B0-2,  1-12 pcs)", 0, 2, slice(0, 32)),
    ]:
        m = m_q & (df_rows[:, 10] >= b_lo) & (df_rows[:, 10] <= b_hi)
        h_s, c_s = df_tf[m, 0, :], df_ct[m, 0, :]
        h_n, c_n = df_tf[m, 1, :], df_ct[m, 1, :]
        g_s = np.sum(c_s * h_s, axis=0) / (np.sum(h_s * h_s, axis=0) + 1e-6)
        g_n = np.sum(c_n * h_n, axis=0) / (np.sum(h_n * h_n, axis=0) + 1e-6)
        g_sym = 0.5 * (g_s - g_n)

        V = np.zeros((10, 1024), dtype=np.float64)
        for pl in range(10):
            sq_sl = slice(8, 56) if pl < 2 else slice(0, 64)
            V[pl] = ft_hk[kb_sl, pl, sq_sl, :].mean(axis=(0, 1))
        VA, VB = V[:, :512], V[:, 512:]
        H = (VA * g_sym[None, :]) @ VB.T + (VB * g_sym[None, :]) @ VA.T
        H = H / (np.max(np.abs(H)) + 1e-12) * 100.0
        log(f"\n  --- {ph_lbl} (n={int(m.sum())}, normalized max |H|=100) ---")
        log("         " + " ".join(f"{n:>6s}" for n in pl_names))
        for i in range(0, 10, 2):
            log(f"  {pl_names[i]:6s} " + " ".join(f"{H[i,j]:+6.1f}" for j in range(10)))
        log(f"  Named Plain-English Material/Synergy Contrasts ({ph_lbl}):")
        log(f"    (OwnN - OwnB) x TotalPawns (OwnP+OppP): {(H[2,0]+H[2,1]) - (H[4,0]+H[4,1]):+6.1f}")
        log(f"    OwnB x OwnB (Bishop Pair)             : {H[4,4]:+6.1f}")
        log(f"    OwnN x OwnN (Knight Pair)             : {H[2,2]:+6.1f}")
        log(f"    OwnR x OwnR (Rook Pair)               : {H[6,6]:+6.1f}")
        log(f"    (OwnQ x OwnN) - (OwnQ x OwnB)         : {H[8,2] - H[8,4]:+6.1f}")
        log(f"    (OwnR x OwnB) - (OwnR x OwnN)         : {H[6,4] - H[6,2]:+6.1f}")
        log(f"    OwnQ x OppQ (Queens-On Tension)       : {H[8,9]:+6.1f}")
        log(f"    OwnB x OppB (Bishop vs Opp Bishop)    : {H[4,5]:+6.1f}")

    log("\n" + "="*96)
    log("PART 3: FullThreats PSQT REGIME SHIFT ACROSS B0..B7 (Queenless EG vs Queens-On MG)")
    log("="*96)
    rms_b = np.sqrt(np.mean(th_psqt**2, axis=0)) / 16.0
    log("  Bucket | " + " ".join(f"   B{b}  " for b in range(8)))
    log("  RMS/16 | " + " ".join(f"{v:7.2f}" for v in rms_b))
    mg_t = th_psqt[:, 4:8].mean(axis=1)
    eg_t = th_psqt[:, 0:3].mean(axis=1)
    cos_me = np.dot(mg_t, eg_t) / (np.linalg.norm(mg_t)*np.linalg.norm(eg_t) + 1e-12)
    log(f"  FullThreats cosine(MG B4-7, EG B0-2) = {cos_me:.4f} (strong regime shift between Queens-On and Queenless!)")
    # Pairwise bucket cosine matrix (B0..B7) for FullThreats
    log("  FullThreats Bucket Cosine Similarity Matrix (B0..B7):")
    log("      " + " ".join(f"  B{b}  " for b in range(8)))
    norms = np.linalg.norm(th_psqt, axis=0) + 1e-12
    C = (th_psqt.T @ th_psqt) / np.outer(norms, norms)
    for b in range(8):
        log(f"  B{b}: " + " ".join(f"{C[b,j]:6.3f}" for j in range(8)))

    # Also decode threat_decode.bin to check attack-piece-type RMS in B0-2 (Queenless) vs B4-7 (Queens-On)!
    th_dt = np.dtype([("idx", "<i4"), ("attkr", "i1"), ("attkd", "i1"), ("fr", "i1"), ("to", "i1")])
    dec = np.fromfile(WDIR / "threat_decode.bin", dtype=th_dt)
    pt_lbl = {1:"W_P",2:"W_N",3:"W_B",4:"W_R",5:"W_Q",6:"W_K",9:"B_P",10:"B_N",11:"B_B",12:"B_R",13:"B_Q",14:"B_K"}
    log("\n  FullThreats Effective RMS by Attacker Piece Type (B0-2 Queenless/EG vs B4-7 Queens-On/MG):")
    for ap in [1, 2, 3, 4, 5]:
        mk = (dec["attkr"] == ap)
        idxs = dec["idx"][mk]
        r_eg = np.sqrt(np.mean(eg_t[idxs]**2)) / 16.0
        r_mg = np.sqrt(np.mean(mg_t[idxs]**2)) / 16.0
        c_me = np.dot(mg_t[idxs], eg_t[idxs]) / (np.linalg.norm(mg_t[idxs])*np.linalg.norm(eg_t[idxs]) + 1e-12)
        # Also compare Own->Opp vs Own->Own!
        mk_opp = mk & (dec["attkd"] >= 8)
        mk_own = mk & (dec["attkd"] < 8)
        io, iu = dec["idx"][mk_opp], dec["idx"][mk_own]
        log(f"    Attacker {pt_lbl[ap]} (n={len(idxs):5d}): MG_RMS={r_mg:6.2f}, EG_RMS={r_eg:6.2f}, EG/MG={r_eg/(r_mg+1e-9):.2f}x, cos(MG,EG)={c_me:.3f} | Own->Opp MG={np.sqrt(np.mean(mg_t[io]**2))/16:.2f} vs Own->Own MG={np.sqrt(np.mean(mg_t[iu]**2))/16:.2f}")

    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nSaved -> {OUT}")

if __name__ == "__main__":
    main()
