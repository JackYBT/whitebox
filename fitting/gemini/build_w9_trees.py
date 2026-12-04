"""Generate Wave 9 Stockfish 16 + T3254 candidate trees featuring:
  1. Zero-Loss Speed Engine:
     - Bitboard-Masked Branchless PAWN_PAIRS (Near2Mask[64] + OwnPairScore[64][64] + OppPairDiff[64][64])
     - Direct KKPairScore[64][64] (1 lookup vs 4 lookups + 20 ALU ops)
     - Direct KingSqQFast[4][64] + shared sf19Units & nonPK bitboard
  2. True Empirical-Bayes L2 Regularization (lambda = 2.5e-10 .. 4.5e-10, shrinking rare zones/squares
     smoothly back to their hierarchical parents 1Z/4Z/8Z/12Z & coarse F6 PAWN_PAIRS!).
  3. F32 PAWN_PAIRS_EXACT (909 Scores: 297 own-own + 612 own-opp, exact mirrored file a/b/c/d x df=0,1,2,
     hierarchically folded with coarse F6 PAWN_PAIRS at 0.000% extra runtime cost!).
  4. F36 PHASE4_EXTRA (832 zero-meaned Scores packed into phasePsq[8] = 2 SSE4.1 regs:
     OPP_FLANK_PSQT + OPP_BISH_PSQT + FEW_PAWNS_PSQT + LATE_QMG_PSQT).
  5. F34 KPSQ_20Z_OPPFLANK (12,160 Scores: 12Z split by Same-Flank vs Opposite-Flank castling for
     rank 1-2 kings [16 castled zones + 4 active zones], hierarchically folded 1Z+4Z+8Z+12Z+20Z_OPPFLANK,
     40 buckets = 160 KB, still only 2 active buckets per node!).

Zero neural weights copied. Every table size is documented in sf19_tables.h and w9_manifest.json.
"""
from __future__ import annotations

import json
import re
import shutil
import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE_TREE = HERE / "trees" / "t_3254"

FAM_SIZES = [
    208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208,
    41, 152, 128, 64, 16, 206, 24, 36, 112, 34, 7296, 832, 4864,
    500, 416, 3040, 206,
    4864, 7296, 9728, 294, 40,
    909, 9728, 12160, 14592, 832, 48, 19456, 0,
]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
    "EXISTING_TABLES", "ATK_HARMONY", "MAT_QUAD_ONLY", "XRAY_NONLIN", "R2_POS_34",
    "KPSQ_12Z", "PSQT_4PHASE", "KPSQ_8Z",
    "KBOX_5x5_QSPLIT", "FREE2_PSQT", "KPSQ_5Z", "EXIST_NOTHR",
    "KPSQ_4Z_QSPLIT", "KPSQ_6Z_QSPLIT", "KPSQ_8Z_QSPLIT", "SHELTER_2D_QSPLIT", "R2_CLASSIC_40",
    "PAWN_PAIRS_EXACT", "KPSQ_16Z", "KPSQ_20Z_OPPFLANK", "KPSQ_24Z_OPPFLANK",
    "PHASE4_EXTRA", "PAWN_MACRO_48", "KPSQ_32Z_EXACT", "UNUSED39",
]

MAP_12Z_TO_8Z = [0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]
MAP_12Z_TO_4Z = [0, 0, 1, 2, 0, 0, 1, 2, 3, 3, 3, 3]
# 20Z_OPPFLANK: 0..7 = rank1-2 sameFlank, 8..15 = rank1-2 oppFlank, 16..19 = ab34,cd34,ab58,cd58
MAP_20Z_TO_12Z = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def f6_own_slot(f1: int, r1: int, f2: int, r2: int) -> int:
    df = abs(f1 - f2)
    if df > 2:
        return -1
    is_cen = 1 if (2 <= f1 <= 5 and 2 <= f2 <= 5) else 0
    if df == 0:
        a, d = min(r1, r2), max(r1, r2)
        if a == d:
            return -1
        sl = a * (11 - a) // 2 + (d - a - 1)
    elif df == 1:
        a, d = (r1, r2) if f1 < f2 else (r2, r1)
        if min(f1, f2) >= 4:
            a, d = d, a
        sl = 15 + a * 6 + d
    else:
        a, d = (r1, r2) if f1 < f2 else (r2, r1)
        if min(f1, f2) + 1 >= 4:
            a, d = d, a
        sl = 51 + a * 6 + d
    return is_cen * 87 + sl


def f6_opp_slot(f1: int, r1: int, f2: int, r2: int) -> int:
    df = abs(f1 - f2)
    is_cen = 1 if (2 <= f1 <= 5 and 2 <= f2 <= 5) else 0
    return 174 + is_cen * 108 + df * 36 + r1 * 6 + r2


def f32_own_slot(f1: int, r1: int, f2: int, r2: int) -> int:
    df = abs(f1 - f2)
    if df == 0:
        mf = f1 if f1 < 4 else 7 - f1
        a, d = min(r1, r2), max(r1, r2)
        if a == d:
            return -1
        return mf * 15 + a * (11 - a) // 2 + (d - a - 1)
    elif df == 1:
        lf = min(f1, f2)
        lr, rr = (r1, r2) if f1 < f2 else (r2, r1)
        if lf >= 4:
            lf = 6 - lf
            lr, rr = rr, lr
        if lf < 3:
            return 60 + lf * 36 + lr * 6 + rr
        a, d = min(lr, rr), max(lr, rr)
        return 168 + a * (13 - a) // 2 + (d - a)
    else:
        lf = min(f1, f2)
        lr, rr = (r1, r2) if f1 < f2 else (r2, r1)
        if lf >= 3:
            lf = 5 - lf
            lr, rr = rr, lr
        return 189 + lf * 36 + lr * 6 + rr


def f32_opp_slot(f1: int, r1: int, f2: int, r2: int) -> int:
    opp_f_off = [0, 3, 7, 12]
    opp_f_min = [0, 0, 0, 1]
    mf1, mf2 = f1, f2
    if mf1 >= 4:
        mf1 = 7 - mf1
        mf2 = 7 - mf2
    fidx = opp_f_off[mf1] + (mf2 - opp_f_min[mf1])
    return 297 + fidx * 36 + r1 * 6 + r2


def fold_pawn_pairs_f6_into_f32(f6_mg: np.ndarray, f6_eg: np.ndarray,
                                f32_mg: np.ndarray, f32_eg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hierarchically fold coarse F6 (390) into exact-file F32 (909) by exact enumeration of all valid pairs."""
    out_mg = f32_mg.copy()
    out_eg = f32_eg.copy()
    # Track F6 values mapped to each F32 slot (for symmetric de pair, average the two mirror F6 entries)
    acc_mg = [[] for _ in range(909)]
    acc_eg = [[] for _ in range(909)]
    for f1 in range(8):
        for r1 in range(6):
            for f2 in range(8):
                if abs(f1 - f2) > 2:
                    continue
                for r2 in range(6):
                    # Own-own unordered (f1,r1) < (f2,r2)
                    if (f1, r1) < (f2, r2):
                        s32 = f32_own_slot(f1, r1, f2, r2)
                        s6 = f6_own_slot(f1, r1, f2, r2)
                        if s32 >= 0 and s6 >= 0:
                            acc_mg[s32].append(f6_mg[s6])
                            acc_eg[s32].append(f6_eg[s6])
                    # Own-opp
                    s32 = f32_opp_slot(f1, r1, f2, r2)
                    s6 = f6_opp_slot(f1, r1, f2, r2)
                    acc_mg[s32].append(f6_mg[s6])
                    acc_eg[s32].append(f6_eg[s6])
    for i in range(909):
        assert len(acc_mg[i]) > 0, f"Unmapped F32 slot {i}"
        out_mg[i] += float(np.mean(acc_mg[i]))
        out_eg[i] += float(np.mean(acc_eg[i]))
    return out_mg, out_eg


def load_and_fold_weights(path: Path, scale: float = 1.0) -> tuple[int, dict[int, tuple[np.ndarray, np.ndarray]], int]:
    raw = path.read_bytes()
    first_u32 = struct.unpack_from("<I", raw, 0)[0]
    if first_u32 == 0x52335754:  # R3 64-bit header
        _, D, mlo, mhi = struct.unpack_from("<4I", raw, 0)
        mask = mlo | (mhi << 32)
        vals = np.frombuffer(raw, dtype=np.float32, offset=16)
    else:  # Legacy 32-bit header (e.g. w8_weights/h12z_pquiet.bin)
        mask, D = struct.unpack_from("<II", raw, 0)
        vals = np.frombuffer(raw, dtype=np.float32, offset=8)
    assert len(vals) == 2 * D
    w_mg = vals[:D].astype(np.float64)
    w_eg = vals[D:].astype(np.float64)

    raw_fams: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    off = 0
    for i, sz in enumerate(FAM_SIZES):
        if mask & (1 << i):
            raw_fams[i] = (w_mg[off : off + sz].copy(), w_eg[off : off + sz].copy())
            off += sz
    assert off == D

    folded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    kpsq_target = 34 if 34 in raw_fams else 20
    f1 = raw_fams.get(1)
    f3 = raw_fams.get(3)
    f22 = raw_fams.get(22)
    f20 = raw_fams.get(20)
    f34 = raw_fams.get(34)

    if kpsq_target == 20:
        km = np.zeros(7296, dtype=np.float64)
        ke = np.zeros(7296, dtype=np.float64)
        for z12 in range(12):
            z8 = MAP_12Z_TO_8Z[z12]
            z4 = MAP_12Z_TO_4Z[z12]
            s12 = slice(z12 * 608, (z12 + 1) * 608)
            s8 = slice(z8 * 608, (z8 + 1) * 608)
            s4 = slice(z4 * 608, (z4 + 1) * 608)
            if f1 is not None:  km[s12] += f1[0]; ke[s12] += f1[1]
            if f3 is not None:  km[s12] += f3[0][s4]; ke[s12] += f3[1][s4]
            if f22 is not None: km[s12] += f22[0][s8]; ke[s12] += f22[1][s8]
            if f20 is not None: km[s12] += f20[0][s12]; ke[s12] += f20[1][s12]
        folded[20] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))
    else:  # 34 = KPSQ_20Z_OPPFLANK
        km = np.zeros(12160, dtype=np.float64)
        ke = np.zeros(12160, dtype=np.float64)
        for z20 in range(20):
            z12 = MAP_20Z_TO_12Z[z20]
            z8 = MAP_12Z_TO_8Z[z12]
            z4 = MAP_12Z_TO_4Z[z12]
            s20 = slice(z20 * 608, (z20 + 1) * 608)
            s12 = slice(z12 * 608, (z12 + 1) * 608)
            s8 = slice(z8 * 608, (z8 + 1) * 608)
            s4 = slice(z4 * 608, (z4 + 1) * 608)
            if f1 is not None:  km[s20] += f1[0]; ke[s20] += f1[1]
            if f3 is not None:  km[s20] += f3[0][s4]; ke[s20] += f3[1][s4]
            if f22 is not None: km[s20] += f22[0][s8]; ke[s20] += f22[1][s8]
            if f20 is not None: km[s20] += f20[0][s12]; ke[s20] += f20[1][s12]
            if f34 is not None: km[s20] += f34[0][s20]; ke[s20] += f34[1][s20]
        folded[34] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))

    # Fold KBOX (F5 -> F23)
    bm, be = raw_fams[23][0].copy(), raw_fams[23][1].copy()
    if 5 in raw_fams:
        bm[:250] += raw_fams[5][0]; bm[250:] += raw_fams[5][0]
        be[:250] += raw_fams[5][1]; be[250:] += raw_fams[5][1]
    folded[23] = (np.rint(bm * scale).astype(np.int32), np.rint(be * scale).astype(np.int32))

    # Fold SHELTER_2D (F7 -> F30)
    sm, se = raw_fams[30][0].copy(), raw_fams[30][1].copy()
    if 7 in raw_fams:
        sm[:147] += raw_fams[7][0]; sm[147:] += raw_fams[7][0]
        se[:147] += raw_fams[7][1]; se[147:] += raw_fams[7][1]
    folded[30] = (np.rint(sm * scale).astype(np.int32), np.rint(se * scale).astype(np.int32))

    # Fold PAWN_PAIRS (F6 -> F32 if F32 present, else keep F6)
    if 32 in raw_fams:
        pm, pe = fold_pawn_pairs_f6_into_f32(raw_fams[6][0], raw_fams[6][1], raw_fams[32][0], raw_fams[32][1])
        folded[32] = (np.rint(pm * scale).astype(np.int32), np.rint(pe * scale).astype(np.int32))
    else:
        folded[6] = (np.rint(raw_fams[6][0] * scale).astype(np.int32), np.rint(raw_fams[6][1] * scale).astype(np.int32))

    for fid in (0, 8, 9, 11, 12, 24, 26, 36):
        if fid in raw_fams:
            folded[fid] = (np.rint(raw_fams[fid][0] * scale).astype(np.int32), np.rint(raw_fams[fid][1] * scale).astype(np.int32))

    return mask, folded, kpsq_target


def fmt_score_array(name: str, mg: np.ndarray, eg: np.ndarray, per_line: int = 8) -> str:
    lines = [f"constexpr Score {name}[{len(mg)}] = {{"]
    for i in range(0, len(mg), per_line):
        chunk = ", ".join(f"S({int(mg[j]):4d},{int(eg[j]):4d})" for j in range(i, min(i + per_line, len(mg))))
        comma = "," if i + per_line < len(mg) else ""
        lines.append(f"  {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def build_header(cand_name: str, mask: int, fams: dict[int, tuple[np.ndarray, np.ndarray]], kpsq_fam: int, scale: float) -> tuple[str, dict]:
    kpsq_zones = {20: 12, 34: 20}[kpsq_fam]
    kpsq_nbuckets = kpsq_zones * 2
    has_ppex = 32 in fams
    has_ph4 = 36 in fams
    n_phase = 8 if has_ph4 else 4

    table_sizes = {}
    new_scores = 0
    for fid, (m, _) in fams.items():
        table_sizes[FAM_NAMES[fid]] = len(m)
        if fid == 26:
            new_scores += 66
        elif fid != 0:
            new_scores += len(m)

    parts = [f"""// Auto-generated readable SF19-distilled classical tables for Wave 9 candidate: {cand_name}
// Train mask: 0x{mask:010x} (Empirical-Bayes hierarchically folded), hw=cl0_lazy+fastpp, scale={scale:.2f}
// Deployed table Scores={sum(table_sizes.values())} (new={new_scores}), KPSQ={FAM_NAMES[kpsq_fam]} (buckets={kpsq_nbuckets}), phasePsq[{n_phase}]
// Zero neural weights copied: fitted strictly via WDL logistic regression on SF19 oracle evaluations.
#ifndef SF19_TABLES_H_INCLUDED
#define SF19_TABLES_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "bitboard.h"
#include "types.h"

namespace Stockfish::SF19Tables {{

#define S(mg, eg) make_score(mg, eg)

constexpr int KPSQ_FAM      = {kpsq_fam};
constexpr int KPSQ_ZONES    = {kpsq_zones};
constexpr int KPSQ_NBUCKETS = {kpsq_nbuckets};
constexpr int PHASE_SLOTS   = {n_phase};
constexpr bool PP_EXACT     = {"true" if has_ppex else "false"};

inline int king_zone_4(int mk) {{
    int r = mk >> 3, f = mk & 7;
    return r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0));
}}

inline int king_zone(int mk, int sameFlank) {{
    int r = mk >> 3, f = mk & 7;
    if constexpr (KPSQ_FAM == 34) {{
        return r >= 4 ? (f >= 2 ? 19 : 18) : (r >= 2 ? (f >= 2 ? 17 : 16) : ((sameFlank ? 0 : 8) + r * 4 + f));
    }} else {{
        (void)sameFlank;
        return r >= 4 ? (f >= 2 ? 11 : 10) : (r >= 2 ? (f >= 2 ? 9 : 8) : (r * 4 + f));
    }}
}}

inline int base_psqt_slot(int pt0, int sq) {{
    if (pt0 == 0) {{
        int r = (sq >> 3) - 1;
        return (r >= 0 && r <= 5) ? (r * 8 + (sq & 7)) : -1;
    }}
    int r = sq >> 3, f = sq & 7;
    int ef = f < 4 ? f : 7 - f;
    return 48 + (pt0 - 1) * 32 + r * 4 + ef;
}}

inline int kpsq_slot(int is_opp, int pt0, int sq) {{
    int base = is_opp * 304;
    if (pt0 == 0) {{
        int r = (sq >> 3) - 1;
        return (r >= 0 && r <= 5) ? (base + r * 8 + (sq & 7)) : -1;
    }}
    return base + 48 + (pt0 - 1) * 64 + sq;
}}
"""]
    parts.append(fmt_score_array("BasePsqtDelta", *fams[0]))
    parts.append(fmt_score_array("KpsqTable", *fams[kpsq_fam]))
    parts.append(fmt_score_array("KboxQTable", *fams[23]))
    parts.append("extern Bitboard KBoxMask[COLOR_NB][SQUARE_NB];")
    parts.append("extern uint8_t  KBoxCell[COLOR_NB][SQUARE_NB][SQUARE_NB];")
    parts.append("extern Score    KboxQByPc[2][COLOR_NB][PIECE_NB][25];\n")
    if has_ppex:
        parts.append(fmt_score_array("PawnPairsExactTable", *fams[32]))
    else:
        parts.append(fmt_score_array("PawnPairsTable", *fams[6]))
    parts.append("extern Bitboard Near2Mask[64];")
    parts.append("extern Score    OwnPairScore[64][64];")
    parts.append("extern Score    OppPairDiff[64][64];")
    parts.append("extern Score    KKPairScore[64][64];")
    parts.append("extern Score    KingSqQFast[4][64];\n")
    parts.append(fmt_score_array("Shelter2DQTable", *fams[30]))
    parts.append(fmt_score_array("QlessPsqtTable", *fams[8]))
    parts.append(fmt_score_array("OpenPsqtTable", *fams[9]))
    parts.append(fmt_score_array("Free2PsqtTable", *fams[24]))
    if has_ph4:
        parts.append(fmt_score_array("Phase4ExtraTable", *fams[36]))
    parts.append(fmt_score_array("KKCastleTable", *fams[11]))
    parts.append(fmt_score_array("KingSqQTable", *fams[12]))
    parts.append(fmt_score_array("ExistDelta", *fams[26]))

    parts.append("""
#undef S
} // namespace Stockfish::SF19Tables

#endif // SF19_TABLES_H_INCLUDED
""")
    return "\n".join(parts), {
        "table_sizes": table_sizes,
        "total_scores": sum(table_sizes.values()),
        "new_scores": new_scores,
        "kpsq_fam": FAM_NAMES[kpsq_fam],
        "kpsq_zones": kpsq_zones,
        "kpsq_nbuckets": kpsq_nbuckets,
        "has_ppex": has_ppex,
        "has_ph4": has_ph4,
        "n_phase": n_phase,
    }


def patch_tree(dst: Path, cand_name: str, weight_path: Path, scale: float) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE_TREE, dst)
    mask, fams, kpsq_fam = load_and_fold_weights(weight_path, scale=scale)
    hdr, meta = build_header(cand_name, mask, fams, kpsq_fam, scale)
    (dst / "src" / "sf19_tables.h").write_text(hdr)

    kpsq_nbuckets = meta["kpsq_nbuckets"]
    has_ppex = meta["has_ppex"]
    has_ph4 = meta["has_ph4"]
    n_phase = meta["n_phase"]

    # 1. Patch psqt.h & psqt.cpp
    psqt_h = dst / "src" / "psqt.h"
    t = psqt_h.read_text()
    t = t.replace(
        "extern Score psq[PIECE_NB][SQUARE_NB];",
        f"extern Score psq[PIECE_NB][SQUARE_NB];\n"
        f"  alignas(64) extern Score kpsqFlat[{kpsq_nbuckets}][PIECE_NB][SQUARE_NB];\n"
        f"  alignas(64) extern int32_t phasePsq[PIECE_NB][SQUARE_NB][{n_phase}];",
        1,
    )
    psqt_h.write_text(t)

    psqt_c = dst / "src" / "psqt.cpp"
    t = psqt_c.read_text()
    t = t.replace('#include "types.h"', '#include "types.h"\n#include "sf19_tables.h"', 1)
    t = t.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>', 1)
    t = t.replace(
        "Score psq[PIECE_NB][SQUARE_NB];",
        f"Score psq[PIECE_NB][SQUARE_NB];\n"
        f"alignas(64) Score kpsqFlat[{kpsq_nbuckets}][PIECE_NB][SQUARE_NB];\n"
        f"alignas(64) int32_t phasePsq[PIECE_NB][SQUARE_NB][{n_phase}];",
        1,
    )
    old_l = """      psq[ pc][s] = score + (type_of(pc) == PAWN ? PBonus[rank_of(s)][file_of(s)]
                                                 : Bonus[pc][rank_of(s)][f]);
      psq[~pc][flip_rank(s)] = -psq[pc][s];"""
    new_l = """      Score base_s = score + (type_of(pc) == PAWN ? PBonus[rank_of(s)][file_of(s)]
                                                  : Bonus[pc][rank_of(s)][f]);
      int sl = SF19Tables::base_psqt_slot(int(type_of(pc)) - 1, int(s));
      if (sl >= 0) base_s += SF19Tables::BasePsqtDelta[sl];
      psq[ pc][s] = base_s;
      psq[~pc][flip_rank(s)] = -psq[pc][s];"""
    assert old_l in t
    t = t.replace(old_l, new_l, 1)

    ph4_fill = ""
    if has_ph4:
        ph4_fill = """
                  Score q4 = SF19Tables::Phase4ExtraTable[sl];
                  Score q5 = SF19Tables::Phase4ExtraTable[208 + sl];
                  Score q6 = SF19Tables::Phase4ExtraTable[416 + sl];
                  Score q7 = SF19Tables::Phase4ExtraTable[624 + sl];
                  phasePsq[pc][s][4] = int32_t(c == 0 ? q4 : -q4);
                  phasePsq[pc][s][5] = int32_t(c == 0 ? q5 : -q5);
                  phasePsq[pc][s][6] = int32_t(c == 0 ? q6 : -q6);
                  phasePsq[pc][s][7] = int32_t(c == 0 ? q7 : -q7);"""

    if has_ppex:
        pp_init = """  {
      std::memset(SF19Tables::Near2Mask, 0, sizeof(SF19Tables::Near2Mask));
      std::memset(SF19Tables::OwnPairScore, 0, sizeof(SF19Tables::OwnPairScore));
      std::memset(SF19Tables::OppPairDiff, 0, sizeof(SF19Tables::OppPairDiff));
      static constexpr int opp_f_off[4] = {0, 3, 7, 12};
      static constexpr int opp_f_min[4] = {0, 0, 0, 1};
      auto opp_sc = [&](int s1, int s2) -> Score {
          int r1 = (s1 >> 3) - 1, f1 = s1 & 7, r2 = (s2 >> 3) - 1, f2 = s2 & 7;
          if (unsigned(r1) > 5 || unsigned(r2) > 5 || std::abs(f1 - f2) > 2) return SCORE_ZERO;
          int mf1 = f1, mf2 = f2;
          if (mf1 >= 4) { mf1 = 7 - mf1; mf2 = 7 - mf2; }
          int fidx = opp_f_off[mf1] + (mf2 - opp_f_min[mf1]);
          return SF19Tables::PawnPairsExactTable[297 + fidx * 36 + r1 * 6 + r2];
      };
      for (int s1 = 0; s1 < 64; ++s1) {
          int r1 = (s1 >> 3) - 1, f1 = s1 & 7;
          for (int s2 = 0; s2 < 64; ++s2) {
              int r2 = (s2 >> 3) - 1, f2 = s2 & 7;
              int df = std::abs(f1 - f2);
              if (unsigned(r1) > 5 || unsigned(r2) > 5 || df > 2) continue;
              SF19Tables::Near2Mask[s1] |= square_bb(Square(s2));
              int sl = -1;
              if (df == 0) {
                  int mf = (f1 < 4) ? f1 : (7 - f1);
                  int a = std::min(r1, r2), d = std::max(r1, r2);
                  if (a != d) sl = mf * 15 + a * (11 - a) / 2 + (d - a - 1);
              } else if (df == 1) {
                  int lf = std::min(f1, f2);
                  int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                  if (lf >= 4) { lf = 6 - lf; std::swap(lr, rr); }
                  if (lf < 3) sl = 60 + lf * 36 + lr * 6 + rr;
                  else { int a = std::min(lr, rr), d = std::max(lr, rr); sl = 168 + a * (13 - a) / 2 + (d - a); }
              } else {
                  int lf = std::min(f1, f2);
                  int lr = (f1 < f2) ? r1 : r2, rr = (f1 < f2) ? r2 : r1;
                  if (lf >= 3) { lf = 5 - lf; std::swap(lr, rr); }
                  sl = 189 + lf * 36 + lr * 6 + rr;
              }
              if (sl >= 0) SF19Tables::OwnPairScore[s1][s2] = SF19Tables::PawnPairsExactTable[sl];
              SF19Tables::OppPairDiff[s1][s2] = opp_sc(s1, s2) - opp_sc(s2 ^ 56, s1 ^ 56);
          }
      }
  }"""
    else:
        pp_init = """  {
      std::memset(SF19Tables::Near2Mask, 0, sizeof(SF19Tables::Near2Mask));
      std::memset(SF19Tables::OwnPairScore, 0, sizeof(SF19Tables::OwnPairScore));
      std::memset(SF19Tables::OppPairDiff, 0, sizeof(SF19Tables::OppPairDiff));
      auto opp_sc = [](int s1, int s2) -> Score {
          int r1 = (s1 >> 3) - 1, f1 = s1 & 7, r2 = (s2 >> 3) - 1, f2 = s2 & 7;
          int df = std::abs(f1 - f2);
          if (unsigned(r1) > 5 || unsigned(r2) > 5 || df > 2) return SCORE_ZERO;
          int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
          return SF19Tables::PawnPairsTable[174 + is_cen * 108 + df * 36 + r1 * 6 + r2];
      };
      for (int s1 = 0; s1 < 64; ++s1) {
          int r1 = (s1 >> 3) - 1, f1 = s1 & 7;
          for (int s2 = 0; s2 < 64; ++s2) {
              int r2 = (s2 >> 3) - 1, f2 = s2 & 7;
              int df = std::abs(f1 - f2);
              if (unsigned(r1) > 5 || unsigned(r2) > 5 || df > 2) continue;
              SF19Tables::Near2Mask[s1] |= square_bb(Square(s2));
              int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
              int sl;
              if (df == 0) { int a = std::min(r1, r2), d = std::max(r1, r2); sl = (a == d) ? -1 : (a * (11 - a) / 2 + (d - a - 1)); }
              else if (df == 1) { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) >= 4) std::swap(a, d); sl = 15 + a * 6 + d; }
              else { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) + 1 >= 4) std::swap(a, d); sl = 51 + a * 6 + d; }
              if (sl >= 0) SF19Tables::OwnPairScore[s1][s2] = SF19Tables::PawnPairsTable[is_cen * 87 + sl];
              SF19Tables::OppPairDiff[s1][s2] = opp_sc(s1, s2) - opp_sc(s2 ^ 56, s1 ^ 56);
          }
      }
  }"""

    init_body = f"""
  std::memset(kpsqFlat, 0, sizeof(kpsqFlat));
  for (int z = 0; z < SF19Tables::KPSQ_ZONES; ++z) {{
      for (int fl = 0; fl < 2; ++fl) {{
          int b = z * 2 + fl;
          for (int c = 0; c < 2; ++c) {{
              for (int pt0 = 0; pt0 < 5; ++pt0) {{
                  Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
                  for (int s = 0; s < 64; ++s) {{
                      int sl = SF19Tables::kpsq_slot(c == 0 ? 0 : 1, pt0, s ^ (fl * 7));
                      if (sl >= 0)
                          kpsqFlat[b][pc][s] = SF19Tables::KpsqTable[z * 608 + sl];
                  }}
              }}
          }}
      }}
  }}
  std::memset(phasePsq, 0, sizeof(phasePsq));
  for (int c = 0; c < 2; ++c) {{
      for (int pt0 = 0; pt0 < 6; ++pt0) {{
          Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
          for (int s = 0; s < 64; ++s) {{
              int rs = (c == 0) ? s : (s ^ 56);
              int sl = SF19Tables::base_psqt_slot(pt0, rs);
              if (sl >= 0) {{
                  Score q0 = SF19Tables::QlessPsqtTable[sl];
                  Score q1 = SF19Tables::OpenPsqtTable[sl];
                  Score q2 = SF19Tables::Free2PsqtTable[sl];
                  Score q3 = SF19Tables::Free2PsqtTable[208 + sl];
                  phasePsq[pc][s][0] = int32_t(c == 0 ? q0 : -q0);
                  phasePsq[pc][s][1] = int32_t(c == 0 ? q1 : -q1);
                  phasePsq[pc][s][2] = int32_t(c == 0 ? q2 : -q2);
                  phasePsq[pc][s][3] = int32_t(c == 0 ? q3 : -q3);{ph4_fill}
              }}
          }}
      }}
  }}
  std::memset(SF19Tables::KBoxCell, 0, sizeof(SF19Tables::KBoxCell));
  for (int c = 0; c < 2; ++c) {{
      for (int ksq = 0; ksq < 64; ++ksq) {{
          int rksq = (c == 0) ? ksq : (ksq ^ 56);
          int kfl = (rksq & 7) >= 4 ? 7 : 0;
          int mk = rksq ^ kfl;
          int mkf = mk & 7, mkr = mk >> 3;
          Bitboard m = 0;
          for (int sq = 0; sq < 64; ++sq) {{
              int rsq = ((c == 0) ? sq : (sq ^ 56)) ^ kfl;
              int dx = (rsq & 7) - mkf, dy = (rsq >> 3) - mkr;
              if (dx >= -2 && dx <= 2 && dy >= -1 && dy <= 3) {{
                  m |= (1ULL << sq);
                  SF19Tables::KBoxCell[c][ksq][sq] = uint8_t((dy + 1) * 5 + (dx + 2));
              }}
          }}
          SF19Tables::KBoxMask[c][ksq] = m;
      }}
  }}
  std::memset(SF19Tables::KboxQByPc, 0, sizeof(SF19Tables::KboxQByPc));
  for (int q = 0; q < 2; ++q)
      for (int c = 0; c < 2; ++c)
          for (int pc_c = 0; pc_c < 2; ++pc_c)
              for (int pt = 1; pt <= 5; ++pt) {{
                  Piece pc = make_piece(Color(pc_c), PieceType(pt));
                  int base = q * 250 + (pc_c == c ? 0 : 125) + (pt - 1) * 25;
                  for (int cell = 0; cell < 25; ++cell)
                      SF19Tables::KboxQByPc[q][c][pc][cell] = SF19Tables::KboxQTable[base + cell];
              }}
{pp_init}
  for (int wk = 0; wk < 64; ++wk) {{
      int wf = (wk & 7) >= 4 ? 7 : 0;
      int kzW = SF19Tables::king_zone_4(wk ^ wf);
      for (int bk = 0; bk < 64; ++bk) {{
          int bf = (bk & 7) >= 4 ? 7 : 0;
          int sameFlank = (wf == bf) ? 1 : 0;
          int kzB = SF19Tables::king_zone_4((bk ^ 56) ^ bf);
          int df = std::abs((wk & 7) - (bk & 7));
          int drW = (bk >> 3) - (wk >> 3) + 7;
          int drB = ((wk ^ 56) >> 3) - ((bk ^ 56) >> 3) + 7;
          SF19Tables::KKPairScore[wk][bk] =
                SF19Tables::KKCastleTable[df * 15 + drW]
              + SF19Tables::KKCastleTable[120 + (kzW * 4 + kzB) * 2 + sameFlank]
              - SF19Tables::KKCastleTable[df * 15 + drB]
              - SF19Tables::KKCastleTable[120 + (kzB * 4 + kzW) * 2 + sameFlank];
      }}
  }}
  for (int qbk = 0; qbk < 4; ++qbk)
      for (int sq = 0; sq < 64; ++sq) {{
          int f = sq & 7;
          SF19Tables::KingSqQFast[qbk][sq] = SF19Tables::KingSqQTable[qbk * 32 + (sq >> 3) * 4 + (f < 4 ? f : 7 - f)];
      }}
"""
    extra_defs = (
        "Bitboard KBoxMask[COLOR_NB][SQUARE_NB]; uint8_t KBoxCell[COLOR_NB][SQUARE_NB][SQUARE_NB]; "
        "Score KboxQByPc[2][COLOR_NB][PIECE_NB][25]; Bitboard Near2Mask[64]; Score OwnPairScore[64][64]; "
        "Score OppPairDiff[64][64]; Score KKPairScore[64][64]; Score KingSqQFast[4][64];"
    )
    old_end = "  }\n}\n\n} // namespace PSQT"
    new_end = "  }\n" + init_body + "}\n\n} // namespace PSQT\nnamespace SF19Tables { " + extra_defs + " }\n"
    assert old_end in t
    t = t.replace(old_end, new_end, 1)
    psqt_c.write_text(t)

    # 2. Patch position.h & position.cpp (Cache-Line-0 Lazy StateInfo + phasePsq[4 or 8])
    pos_h = dst / "src" / "position.h"
    pt = pos_h.read_text()
    pt = pt.replace('#include "psqt.h"', '#include "psqt.h"\n#ifdef __SSE2__\n#include <emmintrin.h>\n#endif', 1)
    pt = pt.replace(
        "  Square epSquare;\n\n  // Not copied when making a move",
        "  Square  epSquare;\n"
        "  Score   kpsq[COLOR_NB];\n"
        "  uint8_t kbucket[COLOR_NB];\n\n"
        "  // Not copied when making a move",
        1,
    )
    pt = pt.replace(
        "  Score psq_score() const;",
        "  Score psq_score() const;\n"
        "  Score kpsq_diff() const;\n"
        "  int32_t phase_psq(int i) const { return phasePsq[i]; }",
        1,
    )
    pt = pt.replace("  Score psq;", f"  Score psq;\n  alignas(16) int32_t phasePsq[{n_phase}];", 1)

    if has_ph4:
        add_p = """  psq += PSQT::psq[pc][s];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s]))));
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq + 4),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq + 4)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s] + 4))));
#else
  for (int i = 0; i < 8; ++i) phasePsq[i] += PSQT::phasePsq[pc][s][i];
#endif"""
        sub_p = """  psq -= PSQT::psq[pc][s];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s]))));
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq + 4),
      _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq + 4)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s] + 4))));
#else
  for (int i = 0; i < 8; ++i) phasePsq[i] -= PSQT::phasePsq[pc][s][i];
#endif"""
        mov_p = """  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][to])),
                                  _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][from])))));
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq + 4),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq + 4)),
                    _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][to] + 4)),
                                  _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][from] + 4)))));
#else
  for (int i = 0; i < 8; ++i) phasePsq[i] += PSQT::phasePsq[pc][to][i] - PSQT::phasePsq[pc][from][i];
#endif"""
    else:
        add_p = """  psq += PSQT::psq[pc][s];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s]))));
#else
  for (int i = 0; i < 4; ++i) phasePsq[i] += PSQT::phasePsq[pc][s][i];
#endif"""
        sub_p = """  psq -= PSQT::psq[pc][s];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][s]))));
#else
  for (int i = 0; i < 4; ++i) phasePsq[i] -= PSQT::phasePsq[pc][s][i];
#endif"""
        mov_p = """  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];
#ifdef __SSE2__
  _mm_store_si128(reinterpret_cast<__m128i*>(phasePsq),
      _mm_add_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(phasePsq)),
                    _mm_sub_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][to])),
                                  _mm_load_si128(reinterpret_cast<const __m128i*>(PSQT::phasePsq[pc][from])))));
#else
  for (int i = 0; i < 4; ++i) phasePsq[i] += PSQT::phasePsq[pc][to][i] - PSQT::phasePsq[pc][from][i];
#endif"""

    pt = pt.replace("  psq += PSQT::psq[pc][s];", add_p, 1)
    pt = pt.replace("  psq -= PSQT::psq[pc][s];", sub_p, 1)
    pt = pt.replace("  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];", mov_p, 1)
    pos_h.write_text(pt)

    pos_c = dst / "src" / "position.cpp"
    pc = pos_c.read_text()
    pc = pc.replace('#include "position.h"', '#include "position.h"\n#include "sf19_tables.h"', 1)
    helpers = """
namespace {
inline uint8_t calc_kbucket(const Position& pos, Color c) {
    int rk = int(relative_square(c, pos.square<KING>(c)));
    int fl = (rk & 7) >= 4 ? 1 : 0;
    int sameFlank = 1;
    if constexpr (SF19Tables::KPSQ_FAM == 34) {
        int ofl = (int(pos.square<KING>(~c)) & 7) >= 4 ? 1 : 0;
        sameFlank = (fl == ofl) ? 1 : 0;
    }
    int z = SF19Tables::king_zone(rk ^ (fl * 7), sameFlank);
    return uint8_t(z * 2 + fl);
}
} // namespace

Score Position::kpsq_diff() const {
    if (st->kbucket[WHITE] == 0xFF) {
        uint8_t b = calc_kbucket(*this, WHITE);
        st->kbucket[WHITE] = b;
        const auto& tbl = PSQT::kpsqFlat[b];
        Score s = SCORE_ZERO;
        Bitboard occ = pieces() ^ pieces(KING);
        while (occ) { Square sq = pop_lsb(occ); s += tbl[board[sq]][sq]; }
        st->kpsq[WHITE] = s;
    }
    if (st->kbucket[BLACK] == 0xFF) {
        uint8_t b = calc_kbucket(*this, BLACK);
        st->kbucket[BLACK] = b;
        const auto& tbl = PSQT::kpsqFlat[b];
        Score s = SCORE_ZERO;
        Bitboard occ = pieces() ^ pieces(KING);
        while (occ) { Square sq = pop_lsb(occ); s += tbl[Piece(board[sq] ^ 8)][flip_rank(sq)]; }
        st->kpsq[BLACK] = s;
    }
    return st->kpsq[WHITE] - st->kpsq[BLACK];
}
"""
    pc = pc.replace("void Position::set_state() const {", helpers + "\nvoid Position::set_state() const {", 1)
    pc = pc.replace(
        "  st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;",
        "  st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = VALUE_ZERO;\n"
        "  st->kpsq[WHITE] = st->kpsq[BLACK] = SCORE_ZERO;\n"
        "  st->kbucket[WHITE] = st->kbucket[BLACK] = 0xFF;",
        1,
    )
    old_cas = """      do_castling<true>(us, from, to, rfrom, rto);

      k ^= Zobrist::psq[captured][rfrom] ^ Zobrist::psq[captured][rto];"""
    new_cas = """      do_castling<true>(us, from, to, rfrom, rto);

      st->kbucket[us] = 0xFF;
      if constexpr (SF19Tables::KPSQ_FAM == 34) {
          if (st->kbucket[them] != 0xFF && calc_kbucket(*this, them) != st->kbucket[them])
              st->kbucket[them] = 0xFF;
      }
      if (st->kbucket[them] != 0xFF) {
          uint8_t bt = st->kbucket[them];
          if (them == WHITE)
              st->kpsq[WHITE] += PSQT::kpsqFlat[bt][captured][rto] - PSQT::kpsqFlat[bt][captured][rfrom];
          else
              st->kpsq[BLACK] += PSQT::kpsqFlat[bt][Piece(captured ^ 8)][flip_rank(rto)] - PSQT::kpsqFlat[bt][Piece(captured ^ 8)][flip_rank(rfrom)];
      }

      k ^= Zobrist::psq[captured][rfrom] ^ Zobrist::psq[captured][rto];"""
    assert old_cas in pc
    pc = pc.replace(old_cas, new_cas, 1)

    old_cap = """      // Update board and piece lists
      remove_piece(capsq);"""
    new_cap = """      // Update board and piece lists
      remove_piece(capsq);
      if (st->kbucket[WHITE] != 0xFF)
          st->kpsq[WHITE] -= PSQT::kpsqFlat[st->kbucket[WHITE]][captured][capsq];
      if (st->kbucket[BLACK] != 0xFF)
          st->kpsq[BLACK] -= PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(captured ^ 8)][flip_rank(capsq)];"""
    assert old_cap in pc
    pc = pc.replace(old_cap, new_cap, 1)

    old_mov = """      move_piece(from, to);
  }"""
    new_mov = """      move_piece(from, to);
      if (type_of(pc) == KING) {
          if (st->kbucket[us] != 0xFF && calc_kbucket(*this, us) != st->kbucket[us])
              st->kbucket[us] = 0xFF;
          if constexpr (SF19Tables::KPSQ_FAM == 34) {
              if (st->kbucket[them] != 0xFF && calc_kbucket(*this, them) != st->kbucket[them])
                  st->kbucket[them] = 0xFF;
          }
      } else {
          if (st->kbucket[WHITE] != 0xFF)
              st->kpsq[WHITE] += PSQT::kpsqFlat[st->kbucket[WHITE]][pc][to] - PSQT::kpsqFlat[st->kbucket[WHITE]][pc][from];
          if (st->kbucket[BLACK] != 0xFF)
              st->kpsq[BLACK] += PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(pc ^ 8)][flip_rank(to)] - PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(pc ^ 8)][flip_rank(from)];
      }
  }"""
    assert old_mov in pc
    pc = pc.replace(old_mov, new_mov, 1)

    old_pro = """          remove_piece(to);
          put_piece(promotion, to);"""
    new_pro = """          remove_piece(to);
          put_piece(promotion, to);
          if (st->kbucket[WHITE] != 0xFF)
              st->kpsq[WHITE] += PSQT::kpsqFlat[st->kbucket[WHITE]][promotion][to] - PSQT::kpsqFlat[st->kbucket[WHITE]][pc][to];
          if (st->kbucket[BLACK] != 0xFF)
              st->kpsq[BLACK] += PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(promotion ^ 8)][flip_rank(to)] - PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(pc ^ 8)][flip_rank(to)];"""
    assert old_pro in pc
    pc = pc.replace(old_pro, new_pro, 1)
    pos_c.write_text(pc)

    # 3. Patch pawns.h & pawns.cpp (exact 96B Entry + Fast Bitboard-Masked PAWN_PAIRS!)
    ph_p = dst / "src" / "pawns.h"
    pt = ph_p.read_text()
    pt = pt.replace(
        "  Score pawn_score(Color c) const { return scores[c]; }",
        "  Score pawn_score(Color c) const { return scores[c]; }\n  Score king_extra(Color c, int oppQ) const { return kingExtra[c][oppQ]; }",
        1,
    )
    pt = pt.replace(
        "  Square kingSquares[COLOR_NB];\n  Score kingSafety[COLOR_NB];\n  int castlingRights[COLOR_NB];",
        "  Score kingSafety[COLOR_NB];\n  Score kingExtra[COLOR_NB][2];\n  uint8_t kingSquares[COLOR_NB];\n  uint8_t castlingRights[COLOR_NB];",
        1,
    )
    pt = pt.replace(
        "    return  kingSquares[Us] == pos.square<KING>(Us) && castlingRights[Us] == pos.castling_rights(Us)",
        "    return  kingSquares[Us] == uint8_t(pos.square<KING>(Us)) && castlingRights[Us] == uint8_t(pos.castling_rights(Us))",
        1,
    )
    ph_p.write_text(pt)

    pc_p = dst / "src" / "pawns.cpp"
    pt = pc_p.read_text()
    pt = pt.replace('#include "thread.h"', '#include "thread.h"\n#include "sf19_tables.h"', 1)
    pt = pt.replace("    e->kingSquares[Us] = SQ_NONE;", "    e->kingSquares[Us] = uint8_t(SQ_NONE);", 1)
    pt = pt.replace("  kingSquares[Us] = ksq;\n  castlingRights[Us] = pos.castling_rights(Us);",
                    "  kingSquares[Us] = uint8_t(ksq);\n  castlingRights[Us] = uint8_t(pos.castling_rights(Us));", 1)

    emg, eeg = fams[26]
    def upd_sc(name, orig_mg, orig_eg, idx):
        return f"constexpr Score {name} = S({orig_mg + int(emg[idx])}, {orig_eg + int(eeg[idx])});"
    for old_s, new_s in [
        ("constexpr Score Backward      = S( 6, 19);", upd_sc("Backward", 6, 19, 186)),
        ("constexpr Score Doubled       = S(11, 51);", upd_sc("Doubled", 11, 51, 187)),
        ("constexpr Score DoubledEarly  = S(17,  7);", upd_sc("DoubledEarly", 17, 7, 188)),
        ("constexpr Score Isolated      = S( 1, 20);", upd_sc("Isolated", 1, 20, 189)),
        ("constexpr Score WeakLever     = S( 2, 57);", upd_sc("WeakLever", 2, 57, 190)),
        ("constexpr Score WeakUnopposed = S(15, 18);", upd_sc("WeakUnopposed", 15, 18, 191)),
        ("constexpr Score BlockedPawn[2] = { S(-19, -8), S(-7, 3) };",
         f"constexpr Score BlockedPawn[2] = {{ S({-19+int(emg[192])}, {-8+int(eeg[192])}), S({-7+int(emg[193])}, {3+int(eeg[193])}) }};"),
        ("constexpr Score KingOnFile[2][2] = {{ S(-18,11), S(-6,-3)  },\n                                     {  S(  0, 0), S( 5,-4) }};",
         f"constexpr Score KingOnFile[2][2] = {{{{ S({-18+int(emg[201])},{11+int(eeg[201])}), S({-6+int(emg[202])},{-3+int(eeg[202])}) }},\n"
         f"                                     {{ S({int(emg[203])},{int(eeg[203])}), S({5+int(emg[204])},{-4+int(eeg[204])}) }}}};"),
    ]:
        assert old_s in pt
        pt = pt.replace(old_s, new_s, 1)
    pt = pt.replace(
        "            score += make_score(v, v * (r - 2) / 4);",
        """            score += make_score(v, v * (r - 2) / 4);
            if (r >= 1 && r <= 6) score += SF19Tables::ExistDelta[194 + r - 1] * (2 + bool(phalanx) - bool(opposed));
            score += SF19Tables::ExistDelta[200] * popcount(support);""",
        1,
    )

    pp_code = """
  {
      Bitboard wp = pos.pieces(WHITE, PAWN), bp = pos.pieces(BLACK, PAWN);
      Score ppW = SCORE_ZERO, ppB = SCORE_ZERO;
      Bitboard w = wp;
      while (w) {
          int s1 = int(pop_lsb(w));
          Bitboard mask = SF19Tables::Near2Mask[s1];
          Bitboard t = w & mask;
          const Score* ownRow = SF19Tables::OwnPairScore[s1];
          while (t) ppW += ownRow[pop_lsb(t)];
          Bitboard o = bp & mask;
          const Score* oppRow = SF19Tables::OppPairDiff[s1];
          while (o) ppW += oppRow[pop_lsb(o)];
      }
      Bitboard b = bp;
      while (b) {
          int s1 = int(pop_lsb(b));
          Bitboard t = b & SF19Tables::Near2Mask[s1];
          const Score* ownRow = SF19Tables::OwnPairScore[s1 ^ 56];
          while (t) ppB += ownRow[int(pop_lsb(t)) ^ 56];
      }
      e->scores[WHITE] += ppW;
      e->scores[BLACK] += ppB;
  }
"""
    old_pe = "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n\n  return e;"
    assert old_pe in pt
    pt = pt.replace(old_pe, "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n" + pp_code + "\n  return e;", 1)

    pt = pt.replace("  Score shelter = evaluate_shelter<Us>(pos, ksq);",
                    "  kingExtra[Us][0] = kingExtra[Us][1] = SCORE_ZERO;\n  Score shelter = evaluate_shelter<Us>(pos, ksq);", 1)
    old_sh = "      int d = edge_distance(f);\n      bonus += make_score(ShelterStrength[d][ourRank], 0);"
    new_sh = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);
      if (ksq == pos.square<KING>(Us)) {
          int rel_idx = (file_of(ksq) >= FILE_E) ? (int(center) + 1 - int(f)) : (int(f) - (int(center) - 1));
          int idx = rel_idx * 49 + std::min(ourRank, 6) * 7 + std::min(theirRank, 6);
          const_cast<Entry*>(this)->kingExtra[Us][0] += SF19Tables::Shelter2DQTable[idx];
          const_cast<Entry*>(this)->kingExtra[Us][1] += SF19Tables::Shelter2DQTable[147 + idx];
      }"""
    assert old_sh in pt
    pt = pt.replace(old_sh, new_sh, 1)

    kb_p = """
  {
      Bitboard mask = SF19Tables::KBoxMask[Us][ksq];
      Bitboard op = pos.pieces(Us, PAWN) & mask, tp = pos.pieces(~Us, PAWN) & mask;
      if (op | tp) {
          const uint8_t* cmap = SF19Tables::KBoxCell[Us][ksq];
          Score ke0 = SCORE_ZERO, ke1 = SCORE_ZERO;
          const Score* own0 = SF19Tables::KboxQByPc[0][Us][make_piece(Us, PAWN)];
          const Score* own1 = SF19Tables::KboxQByPc[1][Us][make_piece(Us, PAWN)];
          const Score* opp0 = SF19Tables::KboxQByPc[0][Us][make_piece(~Us, PAWN)];
          const Score* opp1 = SF19Tables::KboxQByPc[1][Us][make_piece(~Us, PAWN)];
          while (op) { uint8_t cell = cmap[pop_lsb(op)]; ke0 += own0[cell]; ke1 += own1[cell]; }
          while (tp) { uint8_t cell = cmap[pop_lsb(tp)]; ke0 += opp0[cell]; ke1 += opp1[cell]; }
          kingExtra[Us][0] += ke0;
          kingExtra[Us][1] += ke1;
      }
  }
"""
    pt = pt.replace("  return shelter - make_score(0, 16 * minPawnDist);", kb_p + "  return shelter - make_score(0, 16 * minPawnDist);", 1)
    pc_p.write_text(pt)

    # 4. Patch evaluate.cpp
    ev_p = dst / "src" / "evaluate.cpp"
    et = ev_p.read_text()
    et = et.replace('#include "pawns.h"', '#include "pawns.h"\n#include "sf19_tables.h"', 1)

    orig_mob = [
        [(-62,-79), (-53,-57), (-12,-31), (-3,-17), (3,7), (12,13), (21,16), (28,21), (37,26)],
        [(-47,-59), (-20,-25), (14,-8), (29,12), (39,21), (53,40), (53,56), (60,58), (62,65), (69,72), (78,78), (83,87), (91,88), (96,98)],
        [(-60,-82), (-24,-15), (0,17), (3,43), (4,72), (14,100), (20,102), (30,122), (41,133), (41,139), (41,153), (45,160), (57,165), (58,170), (67,175)],
        [(-29,-49), (-16,-29), (-8,-8), (-8,17), (18,39), (25,54), (23,59), (37,73), (41,76), (54,95), (65,95), (68,101), (69,124), (70,128), (70,132), (70,133), (71,136), (72,140), (74,147), (76,149), (90,153), (104,169), (105,171), (106,171), (112,178), (114,185), (114,187), (119,221)],
    ]
    moff = [0, 9, 23, 38]
    mob_lines = ["  constexpr Score MobilityBonusQ[2][4][32] = {"]
    for q in range(2):
        mob_lines.append("    {")
        for pt_i in range(4):
            elems = [f"S({om + int(emg[q * 66 + moff[pt_i] + m_i]):4d},{oe + int(eeg[q * 66 + moff[pt_i] + m_i]):4d})"
                     for m_i, (om, oe) in enumerate(orig_mob[pt_i])]
            mob_lines.append("      { " + ", ".join(elems) + " },")
        mob_lines.append("    },")
    mob_lines.append("  };")
    et = re.sub(r"  constexpr Score MobilityBonus\[\]\[32\] = \{.*?\n  \};", "\n".join(mob_lines), et, count=1, flags=re.S)
    et = et.replace(
        "        mobility[Us] += MobilityBonus[Pt - 2][mob];",
        "        mobility[Us] += MobilityBonusQ[pos.count<QUEEN>() == 0][Pt - 2][mob];",
        1,
    )

    def sc_str(om, oe, idx):
        return f"S({om + int(emg[idx]):4d}, {oe + int(eeg[idx]):4d})"
    const_reps = [
        ("constexpr Score BishopPawns[int(FILE_NB) / 2] = {\n    S(3, 8), S(3, 9), S(2, 7), S(3, 7)\n  };",
         f"constexpr Score BishopPawns[int(FILE_NB) / 2] = {{\n    {sc_str(3,8,139)}, {sc_str(3,9,140)}, {sc_str(2,7,141)}, {sc_str(3,7,142)}\n  }};"),
        ("constexpr Score KingProtector[] = { S(9, 9), S(7, 9) };", f"constexpr Score KingProtector[] = {{ {sc_str(9,9,137)}, {sc_str(7,9,138)} }};"),
        ("constexpr Score Outpost[] = { S(54, 34), S(31, 25) };", f"constexpr Score Outpost[] = {{ {sc_str(54,34,132)}, {sc_str(31,25,133)} }};"),
        ("constexpr Score PassedRank[RANK_NB] = {\n    S(0, 0), S(2, 38), S(15, 36), S(22, 50), S(64, 81), S(166, 184), S(284, 269)\n  };",
         f"constexpr Score PassedRank[RANK_NB] = {{\n    S(0, 0), {sc_str(2,38,152)}, {sc_str(15,36,153)}, {sc_str(22,50,154)}, {sc_str(64,81,155)}, {sc_str(166,184,156)}, {sc_str(284,269,157)}\n  }};"),
        ("constexpr Score RookOnClosedFile = S(10, 5);", f"constexpr Score RookOnClosedFile = {sc_str(10,5,147)};"),
        ("constexpr Score RookOnOpenFile[] = { S(18, 8), S(49, 26) };", f"constexpr Score RookOnOpenFile[] = {{ {sc_str(18,8,145)}, {sc_str(49,26,146)} }};"),
        ("constexpr Score UncontestedOutpost  = S(  0, 10);", f"constexpr Score UncontestedOutpost  = {sc_str(0,10,135)};"),
        ("constexpr Score BishopOnKingRing    = S( 24,  0);", f"constexpr Score BishopOnKingRing    = {sc_str(24,0,151)};"),
        ("constexpr Score BishopXRayPawns     = S(  4,  5);", f"constexpr Score BishopXRayPawns     = {sc_str(4,5,143)};"),
        ("constexpr Score LongDiagonalBishop  = S( 45,  0);", f"constexpr Score LongDiagonalBishop  = {sc_str(45,0,144)};"),
        ("constexpr Score MinorBehindPawn     = S( 18,  3);", f"constexpr Score MinorBehindPawn     = {sc_str(18,3,136)};"),
        ("constexpr Score PassedFile          = S( 13,  8);", f"constexpr Score PassedFile          = {sc_str(13,8,158)};"),
        ("constexpr Score ReachableOutpost    = S( 33, 19);", f"constexpr Score ReachableOutpost    = {sc_str(33,19,134)};"),
        ("constexpr Score RookOnKingRing      = S( 16,  0);", f"constexpr Score RookOnKingRing      = {sc_str(16,0,150)};"),
        ("constexpr Score TrappedRook         = S( 55, 13);", f"constexpr Score TrappedRook         = {sc_str(55,13,148)};"),
        ("constexpr Score WeakQueen           = S( 57, 19);", f"constexpr Score WeakQueen           = {sc_str(57,19,149)};"),
    ]
    for old_s, new_s in const_reps:
        assert old_s in et
        et = et.replace(old_s, new_s, 1)
    old_pk = """            // If blockSq is not the queening square then consider also a second push
            if (r != RANK_7)
                bonus -= make_score(0, king_proximity(Us, blockSq + Up) * w);"""
    new_pk = old_pk + """
            bonus += SF19Tables::ExistDelta[159] * ((king_proximity(Them, blockSq) * 19 / 4) * w / 16)
                   - SF19Tables::ExistDelta[160] * ((king_proximity(Us, blockSq) * 2 + (r != RANK_7 ? king_proximity(Us, blockSq + Up) : 0)) * w / 16);"""
    et = et.replace(old_pk, new_pk, 1)
    et = et.replace("                bonus += make_score(k * w, k * w);",
                    "                bonus += make_score(k * w, k * w) + SF19Tables::ExistDelta[161] * (k * w / 32);", 1)

    ph4_eval = ""
    if has_ph4:
        ph4_eval = """
        {
            const Square wk0 = pos.square<KING>(WHITE), bk0 = pos.square<KING>(BLACK);
            if (((int(wk0) & 7) >= 4) != ((int(bk0) & 7) >= 4) && (int(wk0) >> 3) <= 3 && ((int(bk0) ^ 56) >> 3) <= 3)
                score += Score(pos.phase_psq(4));
            if (pos.count<BISHOP>(WHITE) == 1 && pos.count<BISHOP>(BLACK) == 1
                && opposite_colors(pos.square<BISHOP>(WHITE), pos.square<BISHOP>(BLACK)))
                score += Score(pos.phase_psq(5));
            int fewNum = 8 - pos.count<PAWN>();
            if (fewNum > 0) {
                if (fewNum > 8) fewNum = 8;
                Score fs = Score(pos.phase_psq(6));
                score += make_score(mg_value(fs) * fewNum / 8, eg_value(fs) * fewNum / 8);
            }
            if (pos.count<QUEEN>() >= 2 && sf19Units <= 16)
                score += Score(pos.phase_psq(7));
        }"""

    pre_lazy = f"""    score += pos.kpsq_diff();
    if (!pos.count<QUEEN>()) score += Score(pos.phase_psq(0));
    const int sf19Units = pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>();
    {{
        int openNum = sf19Units - 16;
        if (openNum > 0) {{
            if (openNum > 8) openNum = 8;
            Score os = Score(pos.phase_psq(1));
            score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
        }}
        if (pos.count<ALL_PIECES>() <= 12)
            score += Score(pos.phase_psq(2));
        int closedNum = pos.count<PAWN>() - 8;
        if (closedNum > 0) {{
            if (closedNum > 8) closedNum = 8;
            Score cs = Score(pos.phase_psq(3));
            score += make_score(mg_value(cs) * closedNum / 8, eg_value(cs) * closedNum / 8);
        }}{ph4_eval}
    }}
"""
    old_init_s = "    Score score = pos.psq_score() + me->imbalance();"
    assert old_init_s in et
    et = et.replace(old_init_s, old_init_s + "\n" + pre_lazy, 1)

    post_king = """    score += pe->king_extra(WHITE, pos.count<QUEEN>(BLACK) > 0) - pe->king_extra(BLACK, pos.count<QUEEN>(WHITE) > 0);
    {
        const Square wk = pos.square<KING>(WHITE), bk = pos.square<KING>(BLACK);
        const Bitboard nonPK = pos.pieces() ^ pos.pieces(PAWN, KING);
        if (Bitboard nearW = nonPK & SF19Tables::KBoxMask[WHITE][wk]) {
            const uint8_t* cmap = SF19Tables::KBoxCell[WHITE][wk];
            const Score (*pcTbl)[25] = SF19Tables::KboxQByPc[pos.count<QUEEN>(BLACK) > 0][WHITE];
            Score sc = SCORE_ZERO;
            do { Square sq = pop_lsb(nearW); sc += pcTbl[pos.piece_on(sq)][cmap[sq]]; } while (nearW);
            score += sc;
        }
        if (Bitboard nearB = nonPK & SF19Tables::KBoxMask[BLACK][bk]) {
            const uint8_t* cmap = SF19Tables::KBoxCell[BLACK][bk];
            const Score (*pcTbl)[25] = SF19Tables::KboxQByPc[pos.count<QUEEN>(WHITE) > 0][BLACK];
            Score sc = SCORE_ZERO;
            do { Square sq = pop_lsb(nearB); sc += pcTbl[pos.piece_on(sq)][cmap[sq]]; } while (nearB);
            score -= sc;
        }
        score += SF19Tables::KKPairScore[wk][bk];
        int qcnt = pos.count<QUEEN>();
        int qbk = (qcnt >= 2) ? 0 : (qcnt == 1 ? 1 : (sf19Units >= 6 ? 2 : 3));
        score += SF19Tables::KingSqQFast[qbk][wk] - SF19Tables::KingSqQFast[qbk][int(bk) ^ 56];
    }
"""
    old_ak = "    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();"
    assert old_ak in et
    et = et.replace(old_ak, old_ak + "\n" + post_king, 1)
    ev_p.write_text(et)

    meta["train_mask"] = f"0x{mask:010x}"
    meta["scale"] = scale
    meta["weight_file"] = str(weight_path.name)
    return meta


CANDIDATES = [
    ("w9_speed_only",        "../w8_weights/h12z_pquiet.bin",       0.68),
    ("w9_12z_eb_82",         "w9_12z_eb03.bin",                     0.82),
    ("w9_12z_ppex_82",       "w9_12z_ppex_eb03.bin",                0.82),
    ("w9_12z_ppex_ph4_82",   "w9_12z_ppex_ph4_eb035.bin",           0.82),
    ("w9_20zof_ppex_82",     "w9_20zof_ppex_eb035.bin",             0.82),
    ("w9_20zof_ppex_ph4_74", "w9_20zof_ppex_ph4_eb045.bin",         0.74),
    ("w9_20zof_ppex_ph4_82", "w9_20zof_ppex_ph4_eb045.bin",         0.82),
    ("w9_20zof_ppex_ph4_92", "w9_20zof_ppex_ph4_eb045.bin",         0.92),
]


def main() -> None:
    wdir = HERE / "analysis" / "w9_weights"
    manifest = {}
    for name, wfile, sc in CANDIDATES:
        dst = HERE / "trees" / name
        meta = patch_tree(dst, name, (wdir / wfile).resolve(), sc)
        manifest[name] = meta
        print(
            f"Built {name:24s}: kpsq={meta['kpsq_fam']:17s} b={meta['kpsq_nbuckets']:2d} "
            f"ppex={int(meta['has_ppex'])} ph4={int(meta['has_ph4'])} "
            f"total={meta['total_scores']:5d} new={meta['new_scores']:5d} sc={sc}"
        )
    (HERE / "analysis" / "w9_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote analysis/w9_manifest.json")


if __name__ == "__main__":
    main()
