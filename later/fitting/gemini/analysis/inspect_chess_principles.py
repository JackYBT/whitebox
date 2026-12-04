"""Inspect the top readable chess principles learned by our Wave 1 SF19-distilled classical tables."""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FAM_SIZES = [208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
]
FILES = "abcdefgh"


def load(path: Path):
    raw = path.read_bytes()
    mask, D = struct.unpack_from("<II", raw, 0)
    v = np.frombuffer(raw, dtype=np.float32, offset=8)
    mg, eg = v[:D], v[D:]
    out = {}
    off = 0
    for i, sz in enumerate(FAM_SIZES):
        if mask & (1 << i):
            out[FAM_NAMES[i]] = (mg[off : off + sz], eg[off : off + sz])
            off += sz
    return out


def main() -> None:
    fams = load(HERE / "w1_weights" / "allpos_q.bin")
    print("=== 1. BASE_PSQT Top Learned Adjustments (mg, eg) ===")
    mg, eg = fams["BASE_PSQT"]
    # Pawns (48)
    p_items = []
    for r in range(6):
        for f in range(8):
            idx = r * 8 + f
            p_items.append((abs(mg[idx]) + abs(eg[idx]), f"Pawn {FILES[f]}{r+2}", mg[idx], eg[idx]))
    p_items.sort(reverse=True)
    print("  Top Pawn squares:", [(nm, round(float(a)), round(float(b))) for _, nm, a, b in p_items[:8]])
    pnames = ["Knight", "Bishop", "Rook", "Queen", "King"]
    for pi, pn in enumerate(pnames):
        items = []
        for r in range(8):
            for ef in range(4):
                idx = 48 + pi * 32 + r * 4 + ef
                items.append((abs(mg[idx]) + abs(eg[idx]), f"{pn} {FILES[ef]}/{FILES[7-ef]}{r+1}", mg[idx], eg[idx]))
        items.sort(reverse=True)
        print(f"  Top {pn:6s} squares:", [(nm, round(float(a)), round(float(b))) for _, nm, a, b in items[:5]])

    print("\n=== 2. KPSQ_4Z Top Learned King-Relative Patterns (king mirrored to A-D!) ===")
    znames = ["Corner(a1-b2)", "InnerWing(c1-c2)", "Center(d1-d2)", "Active(r3-8)"]
    mg, eg = fams["KPSQ_4Z"]
    kitems = []
    for z in range(4):
        for opp in range(2):
            side = "Enemy" if opp else "Own"
            base = z * 608 + opp * 304
            for r in range(6):
                for f in range(8):
                    idx = base + r * 8 + f
                    kitems.append((abs(mg[idx]) + abs(eg[idx]), f"{znames[z]} {side} Pawn {FILES[f]}{r+2}", mg[idx], eg[idx]))
            for pi, pn in enumerate(["N", "B", "R", "Q"]):
                for sq in range(64):
                    idx = base + 48 + pi * 64 + sq
                    kitems.append((abs(mg[idx]) + abs(eg[idx]), f"{znames[z]} {side} {pn} {FILES[sq&7]}{(sq>>3)+1}", mg[idx], eg[idx]))
    kitems.sort(reverse=True)
    for _, nm, a, b in kitems[:15]:
        print(f"  {nm:34s}: mg={a:+5.1f}  eg={b:+5.1f}")

    print("\n=== 3. SHELTER_2D Top Learned King-Shelter x Storm Patterns ===")
    mg, eg = fams["SHELTER_2D"]
    fnames = ["OuterFile", "KingFile", "InnerFile"]
    sitems = []
    for fi in range(3):
        for o in range(7):
            for t in range(7):
                idx = fi * 49 + o * 7 + t
                sitems.append((abs(mg[idx]) + abs(eg[idx]), f"{fnames[fi]} ourR={o} theirR={t}", mg[idx], eg[idx]))
    sitems.sort(reverse=True)
    for _, nm, a, b in sitems[:10]:
        print(f"  {nm:30s}: mg={a:+5.1f}  eg={b:+5.1f}")

    print("\n=== 4. FAST_STRAT Top Learned Strategic Principles ===")
    mg, eg = fams["FAST_STRAT"]
    st_names = {
        0: "Rook semiopen df=0 eK", 1: "Rook semiopen df=1 eK", 2: "Rook semiopen df=2 eK",
        3: "Rook open df=0 eK", 4: "Rook open df=1 eK", 5: "Rook open df=2 eK",
        6: "Rook on 7th", 7: "Rook on 7th w/ eK on 8th",
        8: "Queen dist=0 eK", 9: "Queen dist=1 eK", 10: "Queen dist=2 eK", 11: "Queen dist=3 eK",
        12: "OppCastle storm r3", 13: "OppCastle storm r4", 14: "OppCastle storm r5", 15: "OppCastle storm r6",
        16: "OppCastle atk pieces on eK wing",
        20: "BishopPair 0-3p", 21: "BishopPair 4-7p", 22: "BishopPair 8-11p", 23: "BishopPair 12-16p",
        24: "Knight 0-3p", 25: "Knight 4-7p", 26: "Knight 8-11p", 27: "Knight 12-16p",
        28: "Bishop same-color own pawns/4", 29: "Bishop same-color enemy pawns/4",
        36: "Pawn islands", 37: "No pawns", 38: "Split flank majorities",
        40: "Queen+Knight synergy", 41: "Queen+Bishop synergy", 42: "Two rooks",
        44: "King center-dist (Q on)/4", 45: "King center-dist (Qless)/4",
        48: "Minors * u/24", 49: "Majors * u/24",
    }
    fitems = [(abs(mg[k]) + abs(eg[k]), nm, mg[k], eg[k]) for k, nm in st_names.items()]
    fitems.sort(reverse=True)
    for _, nm, a, b in fitems[:15]:
        print(f"  {nm:34s}: mg={a:+6.1f}  eg={b:+6.1f}")


if __name__ == "__main__":
    main()
