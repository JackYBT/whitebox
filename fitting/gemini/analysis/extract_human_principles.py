"""Extract concrete, human-readable grandmaster chess principles directly from our winning 0x009be9 SF19-distilled tables."""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FILES = "abcdefgh"
RANKS = "12345678"
PTS = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]

FAM_SIZES = [208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24, 36, 100, 12, 3648, 832, 14]


def sq_name(sq: int) -> str:
    return FILES[sq & 7] + RANKS[sq >> 3]


def main() -> None:
    raw = (HERE / "v4_weights" / "champ_009be9_v4.bin").read_bytes()
    mask, D = struct.unpack_from("<II", raw, 0)
    vals = np.frombuffer(raw, dtype=np.float32, offset=8)
    wm, we = vals[:D] * 0.72, vals[D:] * 0.72
    fams = {}
    off = 0
    for i, sz in enumerate(FAM_SIZES):
        if mask & (1 << i):
            fams[i] = (wm[off : off + sz], we[off : off + sz])
            off += sz

    print("=== 1. KPSQ_4Z (4 Mirrored King Zones, own/opp pieces; king mirrored to a-d files) ===")
    km, ke = fams[3]
    znames = ["Z0:Corner(a1-b2)", "Z1:C-file(c1-c2)", "Z2:Center(d1-d2)", "Z3:Advanced(rank>=3)"]
    for z in range(4):
        base = z * 608
        entries = []
        for is_opp in (0, 1):
            b2 = base + is_opp * 304
            side = "Opp" if is_opp else "Own"
            for r in range(6):
                for f in range(8):
                    idx = b2 + r * 8 + f
                    entries.append((max(abs(km[idx]), abs(ke[idx])), km[idx], ke[idx], f"{side} Pawn@{FILES[f]}{r+2}"))
            for pt in range(1, 5):
                for s in range(64):
                    idx = b2 + 48 + (pt - 1) * 64 + s
                    entries.append((max(abs(km[idx]), abs(ke[idx])), km[idx], ke[idx], f"{side} {PTS[pt]}@{sq_name(s)}"))
        entries.sort(reverse=True)
        print(f"  {znames[z]} (top 8):")
        for _, mg, eg, lbl in entries[:8]:
            print(f"    {lbl:20s}: mg={mg:+5.1f}  eg={eg:+5.1f}")

    print("\n=== 2. KBOX_5x5 (Exact 5x5 Relative Box Around King, dx in -2..+2, dy in -1..+3) ===")
    bm, be = fams[5]
    be_list = []
    for is_opp in (0, 1):
        side = "Opp" if is_opp else "Own"
        for pt in range(5):
            for dy in range(-1, 4):
                for dx in range(-2, 3):
                    idx = is_opp * 125 + pt * 25 + (dy + 1) * 5 + (dx + 2)
                    be_list.append((max(abs(bm[idx]), abs(be[idx])), bm[idx], be[idx], f"{side} {PTS[pt]} dx={dx:+d} dy={dy:+d}"))
    be_list.sort(reverse=True)
    for _, mg, eg, lbl in be_list[:12]:
        print(f"  {lbl:26s}: mg={mg:+5.1f}  eg={eg:+5.1f}")

    print("\n=== 3. SHELTER_2D (2D Own Shelter Rank x Enemy Storm Rank on King Files) ===")
    sm, se = fams[7]
    rnames = ["edge-file", "king-file", "inner-file"]
    se_list = []
    for fi in range(3):
        for our_r in range(7):
            for th_r in range(7):
                idx = fi * 49 + our_r * 7 + th_r
                se_list.append((max(abs(sm[idx]), abs(se[idx])), sm[idx], se[idx], f"{rnames[fi]} ourR={our_r} oppR={th_r}"))
    se_list.sort(reverse=True)
    for _, mg, eg, lbl in se_list[:10]:
        print(f"  {lbl:28s}: mg={mg:+5.1f}  eg={eg:+5.1f}")

    print("\n=== 4. QLESS_PSQT & OPEN_PSQT (Top Phase-Specific Square Shifts) ===")
    for fid, nm in [(8, "QLESS_PSQT"), (9, "OPEN_PSQT")]:
        pm, pe = fams[fid]
        pl = []
        for r in range(6):
            for f in range(8):
                idx = r * 8 + f
                pl.append((max(abs(pm[idx]), abs(pe[idx])), pm[idx], pe[idx], f"Pawn@{FILES[f]}{r+2}"))
        for pt in range(1, 6):
            for r in range(8):
                for ef in range(4):
                    idx = 48 + (pt - 1) * 32 + r * 4 + ef
                    pl.append((max(abs(pm[idx]), abs(pe[idx])), pm[idx], pe[idx], f"{PTS[pt]}@ef{ef}_r{r+1}"))
        pl.sort(reverse=True)
        print(f"  {nm} top 8:")
        for _, mg, eg, lbl in pl[:8]:
            print(f"    {lbl:18s}: mg={mg:+5.1f}  eg={eg:+5.1f}")

    print("\n=== 5. EXISTING_TABLES (Mobility Q vs Qless + Outposts/Passed/Threats/Pawns) ===")
    em, ee = fams[15]
    print("  Rook Mobility (Q>0 vs Q==0) eg deltas [mob 0..14]:")
    print("    Q>0 :", [round(float(ee[23 + i]), 1) for i in range(15)])
    print("    Q==0:", [round(float(ee[66 + 23 + i]), 1) for i in range(15)])
    print("  Knight Mobility (Q>0 vs Q==0) mg deltas [mob 0..8]:")
    print("    Q>0 :", [round(float(em[0 + i]), 1) for i in range(9)])
    print("    Q==0:", [round(float(em[66 + i]), 1) for i in range(9)])


if __name__ == "__main__":
    main()
