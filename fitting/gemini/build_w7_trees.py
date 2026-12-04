"""Generate Round-2 Wave 7 Stockfish 16 + T3254 candidate trees featuring:
  1. EMPIRICAL-BAYES HIERARCHICAL TABLE FOLDING (ZERO extra bytes, ZERO extra runtime NPS!):
     - Nested parent tables (F1 KPSQ_FLANK, F3 KPSQ_4Z, F22 KPSQ_8Z, F27 KPSQ_4Z_QSPLIT -> F29 KPSQ_8Z_QSPLIT;
       F5 KBOX_5x5 -> F23 KBOX_5x5_QSPLIT; F7 SHELTER_2D -> F30 SHELTER_2D_QSPLIT) are trained jointly under L2
       so sparse buckets borrow statistical strength from their parent, then summed in float32 and rounded ONCE
       into ONE single readable classical table per family!
  2. TWO ULTRA-FAST ZERO-SPILL x86-64 HARDWARE MODES:
     - hw='kacc20' (for 4Z): proven 0.895x zero-branch SSE4.1 kacc[20] inside Position (StateInfo 100% untouched!).
     - hw='cl0_lazy' (for 4Z, 8Z, 8Z_QSPLIT): keeps phasePsq[4] (16B, 1 SSE4.1 op) inside Position and adds ONLY
       10 bytes (kpsq[2] + kbucket[2]) to StateInfo BEFORE `key`, keeping `StateInfo::key` at offset 56 <= 64
       (100% inside x86-64 Cache Line 0, ZERO undo_move work for kpsq, 8 KB L1-resident active king slices!).
  3. PURE POSITIONAL F19 R2_POS_34 (34 textbook positional principles, ZERO material-imbalance slots!).
  4. 1,200,000-position DAgger Round-6 corpus (corpus_v6, adding 200k quiet positions from +40.5 / +38.7 Wave 6 games).

Zero neural weights copied. Every table size is documented in sf19_tables.h and w7_manifest.json.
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
    41, 152, 128, 64, 16, 206, 24, 36, 100, 34, 3648, 832, 4864,
    500, 416, 3040, 206,
    4864, 7296, 9728, 294, 40,
]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
    "EXISTING_TABLES", "ATK_HARMONY", "MAT_QUAD_ONLY", "COORD_MATRIX", "R2_POS_34",
    "KPSQ_3Z_QSPLIT", "PSQT_4PHASE", "KPSQ_8Z",
    "KBOX_5x5_QSPLIT", "FREE2_PSQT", "KPSQ_5Z", "EXIST_NOTHR",
    "KPSQ_4Z_QSPLIT", "KPSQ_6Z_QSPLIT", "KPSQ_8Z_QSPLIT", "SHELTER_2D_QSPLIT", "R2_CLASSIC_40",
]

# Exact mathematical refinement map from 8Z zones (0..7) to 4Z parent zones (0..3)
MAP_8Z_TO_4Z = [0, 0, 1, 2, 3, 3, 3, 3]


def load_and_fold_weights(path: Path, scale: float = 1.0) -> tuple[int, dict[int, tuple[np.ndarray, np.ndarray]], int]:
    """Load raw float32 weights, hierarchically fold nested parent tables in float32, then scale & round ONCE."""
    raw = path.read_bytes()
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

    # 1. Fold KPSQ hierarchy (1Z < 4Z < {8Z, 4Z_Q} < 8Z_Q) into ONE single readable KPSQ table!
    kpsq_target = next((fid for fid in (29, 22, 27, 3) if fid in raw_fams), -1)
    assert kpsq_target in (3, 22, 27, 29), f"Unsupported KPSQ target in mask 0x{mask:08x}"
    f1 = raw_fams.get(1)
    f3 = raw_fams.get(3)
    f22 = raw_fams.get(22)
    f27 = raw_fams.get(27)
    f29 = raw_fams.get(29)

    if kpsq_target == 3:
        km = np.zeros(2432, dtype=np.float64)
        ke = np.zeros(2432, dtype=np.float64)
        for z4 in range(4):
            s = slice(z4 * 608, (z4 + 1) * 608)
            if f1 is not None: km[s] += f1[0]; ke[s] += f1[1]
            if f3 is not None: km[s] += f3[0][s]; ke[s] += f3[1][s]
        folded[3] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))
    elif kpsq_target == 22:
        km = np.zeros(4864, dtype=np.float64)
        ke = np.zeros(4864, dtype=np.float64)
        for z8 in range(8):
            z4 = MAP_8Z_TO_4Z[z8]
            s8 = slice(z8 * 608, (z8 + 1) * 608)
            s4 = slice(z4 * 608, (z4 + 1) * 608)
            if f1 is not None:  km[s8] += f1[0]; ke[s8] += f1[1]
            if f3 is not None:  km[s8] += f3[0][s4]; ke[s8] += f3[1][s4]
            if f22 is not None: km[s8] += f22[0][s8]; ke[s8] += f22[1][s8]
        folded[22] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))
    elif kpsq_target == 27:
        km = np.zeros(4864, dtype=np.float64)
        ke = np.zeros(4864, dtype=np.float64)
        for z4 in range(4):
            s4 = slice(z4 * 608, (z4 + 1) * 608)
            for q in range(2):
                sq = slice((z4 * 2 + q) * 608, (z4 * 2 + q + 1) * 608)
                if f1 is not None:  km[sq] += f1[0]; ke[sq] += f1[1]
                if f3 is not None:  km[sq] += f3[0][s4]; ke[sq] += f3[1][s4]
                if f27 is not None: km[sq] += f27[0][sq]; ke[sq] += f27[1][sq]
        folded[27] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))
    elif kpsq_target == 29:
        km = np.zeros(9728, dtype=np.float64)
        ke = np.zeros(9728, dtype=np.float64)
        for z8 in range(8):
            z4 = MAP_8Z_TO_4Z[z8]
            s8 = slice(z8 * 608, (z8 + 1) * 608)
            s4 = slice(z4 * 608, (z4 + 1) * 608)
            for q in range(2):
                sq4 = slice((z4 * 2 + q) * 608, (z4 * 2 + q + 1) * 608)
                sq8 = slice((z8 * 2 + q) * 608, (z8 * 2 + q + 1) * 608)
                if f1 is not None:  km[sq8] += f1[0]; ke[sq8] += f1[1]
                if f3 is not None:  km[sq8] += f3[0][s4]; ke[sq8] += f3[1][s4]
                if f22 is not None: km[sq8] += f22[0][s8]; ke[sq8] += f22[1][s8]
                if f27 is not None: km[sq8] += f27[0][sq4]; ke[sq8] += f27[1][sq4]
                if f29 is not None: km[sq8] += f29[0][sq8]; ke[sq8] += f29[1][sq8]
        folded[29] = (np.rint(km * scale).astype(np.int32), np.rint(ke * scale).astype(np.int32))

    # 2. Fold KBOX hierarchy (F5 -> F23) into ONE KboxQTable[500]
    assert 23 in raw_fams
    bm, be = raw_fams[23][0].copy(), raw_fams[23][1].copy()
    if 5 in raw_fams:
        bm[:250] += raw_fams[5][0]; bm[250:] += raw_fams[5][0]
        be[:250] += raw_fams[5][1]; be[250:] += raw_fams[5][1]
    folded[23] = (np.rint(bm * scale).astype(np.int32), np.rint(be * scale).astype(np.int32))

    # 3. Fold SHELTER_2D hierarchy (F7 -> F30) into ONE Shelter2DQTable[294] (or keep F7 if F30 absent)
    if 30 in raw_fams:
        sm, se = raw_fams[30][0].copy(), raw_fams[30][1].copy()
        if 7 in raw_fams:
            sm[:147] += raw_fams[7][0]; sm[147:] += raw_fams[7][0]
            se[:147] += raw_fams[7][1]; se[147:] += raw_fams[7][1]
        folded[30] = (np.rint(sm * scale).astype(np.int32), np.rint(se * scale).astype(np.int32))
    elif 7 in raw_fams:
        folded[7] = (np.rint(raw_fams[7][0] * scale).astype(np.int32), np.rint(raw_fams[7][1] * scale).astype(np.int32))

    # 4. Copy all remaining non-hierarchical families
    for fid in (0, 6, 8, 9, 11, 12, 19, 24, 26):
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


def build_header(cand_name: str, mask: int, fams: dict[int, tuple[np.ndarray, np.ndarray]], kpsq_fam: int, scale: float, hw: str) -> tuple[str, dict]:
    kpsq_zones = {3: 4, 22: 8, 27: 4, 29: 8}[kpsq_fam]
    kpsq_qsplit = 1 if kpsq_fam in (27, 29) else 0
    kpsq_nbuckets = kpsq_zones * (2 if kpsq_qsplit else 1) * 2

    has_sh2dq = 30 in fams
    has_r2pos = 19 in fams

    table_sizes = {}
    new_scores = 0
    for fid, (m, _) in fams.items():
        table_sizes[FAM_NAMES[fid]] = len(m)
        if fid == 26:
            new_scores += 66
        elif fid != 0:
            new_scores += len(m)

    parts = [f"""// Auto-generated readable SF19-distilled classical tables for Wave 7 candidate: {cand_name}
// Train mask: 0x{mask:08x} (hierarchically folded), hw={hw}, scale={scale:.2f}
// Deployed table Scores={sum(table_sizes.values())} (new={new_scores}), KPSQ={FAM_NAMES[kpsq_fam]} (buckets={kpsq_nbuckets})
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
constexpr int KPSQ_QSPLIT   = {kpsq_qsplit};
constexpr int KPSQ_NBUCKETS = {kpsq_nbuckets};

inline int king_zone_4(int mk) {{
    int r = mk >> 3, f = mk & 7;
    return r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0));
}}

inline int king_zone(int mk) {{
    int r = mk >> 3, f = mk & 7;
    if constexpr (KPSQ_FAM == 22 || KPSQ_FAM == 29) {{
        return r >= 4 ? (f >= 2 ? 7 : 6) : (r >= 2 ? (f >= 2 ? 5 : 4) : f);
    }} else {{
        return king_zone_4(mk);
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
    parts.append(fmt_score_array("PawnPairsTable", *fams[6]))
    parts.append("extern int16_t OwnPairSlot[64][64];")
    parts.append("extern int16_t OppPairSlot[64][64];\n")
    if has_sh2dq:
        parts.append(fmt_score_array("Shelter2DQTable", *fams[30]))
    else:
        parts.append(fmt_score_array("Shelter2DTable", *fams[7]))
    parts.append(fmt_score_array("QlessPsqtTable", *fams[8]))
    parts.append(fmt_score_array("OpenPsqtTable", *fams[9]))
    parts.append(fmt_score_array("Free2PsqtTable", *fams[24]))
    parts.append(fmt_score_array("KKCastleTable", *fams[11]))
    parts.append(fmt_score_array("KingSqQTable", *fams[12]))
    parts.append(fmt_score_array("ExistDelta", *fams[26]))
    if has_r2pos:
        parts.append(fmt_score_array("R2PosTable", *fams[19]))
        parts.append("extern Bitboard FilesBB[256];\n")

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
        "kpsq_qsplit": bool(kpsq_qsplit),
        "kpsq_nbuckets": kpsq_nbuckets,
        "has_sh2dq": has_sh2dq,
        "has_r2pos": has_r2pos,
        "hw": hw,
    }


def patch_tree(dst: Path, cand_name: str, weight_path: Path, scale: float, hw: str) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE_TREE, dst)
    mask, fams, kpsq_fam = load_and_fold_weights(weight_path, scale=scale)
    assert hw in ("kacc20", "cl0_lazy")
    if hw == "kacc20":
        assert kpsq_fam == 3, "hw='kacc20' is exclusively for 4Z (8 buckets + 4 phase slots = 20 int32s)"
    hdr, meta = build_header(cand_name, mask, fams, kpsq_fam, scale, hw)
    (dst / "src" / "sf19_tables.h").write_text(hdr)

    has_sh2dq = 30 in fams
    has_r2pos = 19 in fams
    kpsq_nbuckets = meta["kpsq_nbuckets"]

    # 1. Patch psqt.h, psqt.cpp, position.h, position.cpp
    psqt_h = dst / "src" / "psqt.h"
    psqt_c = dst / "src" / "psqt.cpp"
    pos_h = dst / "src" / "position.h"
    pos_c = dst / "src" / "position.cpp"

    if hw == "kacc20":
        # Proven 0.895x zero-branch SSE4.1 kacc[20] in Position (StateInfo 100% untouched!)
        t = psqt_h.read_text()
        t = t.replace(
            "extern Score psq[PIECE_NB][SQUARE_NB];",
            "extern Score psq[PIECE_NB][SQUARE_NB];\n  alignas(64) extern int32_t kacc[PIECE_NB][SQUARE_NB][20];",
            1,
        )
        psqt_h.write_text(t)

        t = psqt_c.read_text()
        t = t.replace('#include "types.h"', '#include "types.h"\n#include "sf19_tables.h"', 1)
        t = t.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>', 1)
        t = t.replace(
            "Score psq[PIECE_NB][SQUARE_NB];",
            "Score psq[PIECE_NB][SQUARE_NB];\nalignas(64) int32_t kacc[PIECE_NB][SQUARE_NB][20];",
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

        init_body = """
  std::memset(kacc, 0, sizeof(kacc));
  for (int c = 0; c < 2; ++c) {
      for (int pt0 = 0; pt0 < 6; ++pt0) {
          Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
          for (int s = 0; s < 64; ++s) {
              int rs_w = s, rs_b = s ^ 56;
              if (pt0 < 5) {
                  for (int z = 0; z < 4; ++z) {
                      for (int fl = 0; fl < 2; ++fl) {
                          int slW = SF19Tables::kpsq_slot(c == 0 ? 0 : 1, pt0, rs_w ^ (fl * 7));
                          if (slW >= 0) kacc[pc][s][z * 2 + fl] = int32_t(SF19Tables::KpsqTable[z * 608 + slW]);
                          int slB = SF19Tables::kpsq_slot(c == 1 ? 0 : 1, pt0, rs_b ^ (fl * 7));
                          if (slB >= 0) kacc[pc][s][8 + z * 2 + fl] = int32_t(SF19Tables::KpsqTable[z * 608 + slB]);
                      }
                  }
              }
              int sl = SF19Tables::base_psqt_slot(pt0, c == 0 ? rs_w : rs_b);
              if (sl >= 0) {
                  Score q0 = SF19Tables::QlessPsqtTable[sl];
                  Score q1 = SF19Tables::OpenPsqtTable[sl];
                  Score q2 = SF19Tables::Free2PsqtTable[sl];
                  Score q3 = SF19Tables::Free2PsqtTable[208 + sl];
                  kacc[pc][s][16] = int32_t(c == 0 ? q0 : -q0);
                  kacc[pc][s][17] = int32_t(c == 0 ? q1 : -q1);
                  kacc[pc][s][18] = int32_t(c == 0 ? q2 : -q2);
                  kacc[pc][s][19] = int32_t(c == 0 ? q3 : -q3);
              }
          }
      }
  }
"""
        pt = pos_h.read_text()
        pt = pt.replace('#include "psqt.h"', '#include "psqt.h"\n#ifdef __SSE2__\n#include <emmintrin.h>\n#endif', 1)
        pt = pt.replace("  Score psq_score() const;", "  Score psq_score() const;\n  int32_t kacc_at(int i) const { return kacc[i]; }", 1)
        pt = pt.replace("  Score psq;", "  Score psq;\n  alignas(64) int32_t kacc[20];", 1)
        add_code = """  psq += PSQT::psq[pc][s];
#ifdef __SSE2__
  for (int i = 0; i < 5; ++i) {
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][s][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_add_epi32(a, b));
  }
#else
  for (int i = 0; i < 20; ++i) kacc[i] += PSQT::kacc[pc][s][i];
#endif"""
        sub_code = """  psq -= PSQT::psq[pc][s];
#ifdef __SSE2__
  for (int i = 0; i < 5; ++i) {
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][s][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_sub_epi32(a, b));
  }
#else
  for (int i = 0; i < 20; ++i) kacc[i] -= PSQT::kacc[pc][s][i];
#endif"""
        mov_code = """  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];
#ifdef __SSE2__
  for (int i = 0; i < 5; ++i) {
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][to][i * 4]));
      __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][from][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_add_epi32(a, _mm_sub_epi32(b, c)));
  }
#else
  for (int i = 0; i < 20; ++i) kacc[i] += PSQT::kacc[pc][to][i] - PSQT::kacc[pc][from][i];
#endif"""
        pt = pt.replace("  psq += PSQT::psq[pc][s];", add_code, 1)
        pt = pt.replace("  psq -= PSQT::psq[pc][s];", sub_code, 1)
        pt = pt.replace("  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];", mov_code, 1)
        pos_h.write_text(pt)
    else:
        # Cache-Line-0 Lazy StateInfo (ONLY 10B in StateInfo -> `key` at offset 56 <= 64, phasePsq[4] in Position!)
        t = psqt_h.read_text()
        t = t.replace(
            "extern Score psq[PIECE_NB][SQUARE_NB];",
            f"extern Score psq[PIECE_NB][SQUARE_NB];\n"
            f"  alignas(64) extern Score kpsqFlat[{kpsq_nbuckets}][PIECE_NB][SQUARE_NB];\n"
            f"  alignas(64) extern int32_t phasePsq[PIECE_NB][SQUARE_NB][4];",
            1,
        )
        psqt_h.write_text(t)

        t = psqt_c.read_text()
        t = t.replace('#include "types.h"', '#include "types.h"\n#include "sf19_tables.h"', 1)
        t = t.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>', 1)
        t = t.replace(
            "Score psq[PIECE_NB][SQUARE_NB];",
            f"Score psq[PIECE_NB][SQUARE_NB];\n"
            f"alignas(64) Score kpsqFlat[{kpsq_nbuckets}][PIECE_NB][SQUARE_NB];\n"
            f"alignas(64) int32_t phasePsq[PIECE_NB][SQUARE_NB][4];",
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

        init_body = """
  std::memset(kpsqFlat, 0, sizeof(kpsqFlat));
  for (int z = 0; z < SF19Tables::KPSQ_ZONES; ++z) {
      for (int q = 0; q < (SF19Tables::KPSQ_QSPLIT ? 2 : 1); ++q) {
          int zidx = SF19Tables::KPSQ_QSPLIT ? (z * 2 + q) : z;
          for (int fl = 0; fl < 2; ++fl) {
              int b = zidx * 2 + fl;
              for (int c = 0; c < 2; ++c) {
                  for (int pt0 = 0; pt0 < 5; ++pt0) {
                      Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
                      for (int s = 0; s < 64; ++s) {
                          int sl = SF19Tables::kpsq_slot(c == 0 ? 0 : 1, pt0, s ^ (fl * 7));
                          if (sl >= 0)
                              kpsqFlat[b][pc][s] = SF19Tables::KpsqTable[zidx * 608 + sl];
                      }
                  }
              }
          }
      }
  }
  std::memset(phasePsq, 0, sizeof(phasePsq));
  for (int c = 0; c < 2; ++c) {
      for (int pt0 = 0; pt0 < 6; ++pt0) {
          Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
          for (int s = 0; s < 64; ++s) {
              int rs = (c == 0) ? s : (s ^ 56);
              int sl = SF19Tables::base_psqt_slot(pt0, rs);
              if (sl >= 0) {
                  Score q0 = SF19Tables::QlessPsqtTable[sl];
                  Score q1 = SF19Tables::OpenPsqtTable[sl];
                  Score q2 = SF19Tables::Free2PsqtTable[sl];
                  Score q3 = SF19Tables::Free2PsqtTable[208 + sl];
                  phasePsq[pc][s][0] = int32_t(c == 0 ? q0 : -q0);
                  phasePsq[pc][s][1] = int32_t(c == 0 ? q1 : -q1);
                  phasePsq[pc][s][2] = int32_t(c == 0 ? q2 : -q2);
                  phasePsq[pc][s][3] = int32_t(c == 0 ? q3 : -q3);
              }
          }
      }
  }
"""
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
        pt = pt.replace("  Score psq;", "  Score psq;\n  alignas(16) int32_t phasePsq[4];", 1)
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

        pc = pos_c.read_text()
        assert '#include "position.h"' in pc
        pc = pc.replace('#include "position.h"', '#include "position.h"\n#include "sf19_tables.h"', 1)
        helpers = """
namespace {
inline uint8_t calc_kbucket(const Position& pos, Color c) {
    int rk = int(relative_square(c, pos.square<KING>(c)));
    int fl = (rk & 7) >= 4 ? 1 : 0;
    int z = SF19Tables::king_zone(rk ^ (fl * 7));
    if constexpr (SF19Tables::KPSQ_QSPLIT) {
        int q = pos.count<QUEEN>(~c) > 0 ? 1 : 0;
        return uint8_t((z * 2 + q) * 2 + fl);
    }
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
      if constexpr (SF19Tables::KPSQ_QSPLIT) {
          if (type_of(captured) == QUEEN && pieceCount[captured] == 0)
              st->kbucket[us] = 0xFF;
      }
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
          if constexpr (SF19Tables::KPSQ_QSPLIT) {
              if (type_of(promotion) == QUEEN && pieceCount[promotion] == 1)
                  st->kbucket[them] = 0xFF;
          }
          if (st->kbucket[WHITE] != 0xFF)
              st->kpsq[WHITE] += PSQT::kpsqFlat[st->kbucket[WHITE]][promotion][to] - PSQT::kpsqFlat[st->kbucket[WHITE]][pc][to];
          if (st->kbucket[BLACK] != 0xFF)
              st->kpsq[BLACK] += PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(promotion ^ 8)][flip_rank(to)] - PSQT::kpsqFlat[st->kbucket[BLACK]][Piece(pc ^ 8)][flip_rank(to)];"""
        assert old_pro in pc
        pc = pc.replace(old_pro, new_pro, 1)
        pos_c.write_text(pc)

    # Common psqt.cpp tail (KBOX + PAWN_PAIRS + optional FilesBB)
    common_tail = """
  std::memset(SF19Tables::KBoxCell, 0, sizeof(SF19Tables::KBoxCell));
  for (int c = 0; c < 2; ++c) {
      for (int ksq = 0; ksq < 64; ++ksq) {
          int rksq = (c == 0) ? ksq : (ksq ^ 56);
          int kfl = (rksq & 7) >= 4 ? 7 : 0;
          int mk = rksq ^ kfl;
          int mkf = mk & 7, mkr = mk >> 3;
          Bitboard m = 0;
          for (int sq = 0; sq < 64; ++sq) {
              int rsq = ((c == 0) ? sq : (sq ^ 56)) ^ kfl;
              int dx = (rsq & 7) - mkf, dy = (rsq >> 3) - mkr;
              if (dx >= -2 && dx <= 2 && dy >= -1 && dy <= 3) {
                  m |= (1ULL << sq);
                  SF19Tables::KBoxCell[c][ksq][sq] = uint8_t((dy + 1) * 5 + (dx + 2));
              }
          }
          SF19Tables::KBoxMask[c][ksq] = m;
      }
  }
  std::memset(SF19Tables::KboxQByPc, 0, sizeof(SF19Tables::KboxQByPc));
  for (int q = 0; q < 2; ++q)
      for (int c = 0; c < 2; ++c)
          for (int pc_c = 0; pc_c < 2; ++pc_c)
              for (int pt = 1; pt <= 5; ++pt) {
                  Piece pc = make_piece(Color(pc_c), PieceType(pt));
                  int base = q * 250 + (pc_c == c ? 0 : 125) + (pt - 1) * 25;
                  for (int cell = 0; cell < 25; ++cell)
                      SF19Tables::KboxQByPc[q][c][pc][cell] = SF19Tables::KboxQTable[base + cell];
              }
  for (int s1 = 0; s1 < 64; ++s1) {
      int f1 = s1 & 7, r1 = (s1 >> 3) - 1;
      for (int s2 = 0; s2 < 64; ++s2) {
          int f2 = s2 & 7, r2 = (s2 >> 3) - 1;
          int df = std::abs(f1 - f2);
          if (df > 2 || unsigned(r1) > 5 || unsigned(r2) > 5) {
              SF19Tables::OwnPairSlot[s1][s2] = -1;
              SF19Tables::OppPairSlot[s1][s2] = -1;
          } else {
              int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
              int sl;
              if (df == 0) { int a = std::min(r1, r2), d = std::max(r1, r2); sl = (a == d) ? -1 : (a * (11 - a) / 2 + (d - a - 1)); }
              else if (df == 1) { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) >= 4) std::swap(a, d); sl = 15 + a * 6 + d; }
              else { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) + 1 >= 4) std::swap(a, d); sl = 51 + a * 6 + d; }
              SF19Tables::OwnPairSlot[s1][s2] = (sl >= 0) ? int16_t(is_cen * 87 + sl) : -1;
              SF19Tables::OppPairSlot[s1][s2] = int16_t(174 + is_cen * 108 + df * 36 + r1 * 6 + r2);
          }
      }
  }
"""
    extra_defs = [
        "Bitboard KBoxMask[COLOR_NB][SQUARE_NB]; uint8_t KBoxCell[COLOR_NB][SQUARE_NB][SQUARE_NB]; Score KboxQByPc[2][COLOR_NB][PIECE_NB][25];",
        "int16_t OwnPairSlot[64][64]; int16_t OppPairSlot[64][64];",
    ]
    if has_r2pos:
        common_tail += """
  for (int m = 0; m < 256; ++m) {
      Bitboard b = 0;
      for (int f = 0; f < 8; ++f) if (m & (1 << f)) b |= (FileABB << f);
      SF19Tables::FilesBB[m] = b;
  }
"""
        extra_defs.append("Bitboard FilesBB[256];")
    old_end = "  }\n}\n\n} // namespace PSQT"
    new_end = "  }\n" + init_body + common_tail + "}\n\n} // namespace PSQT\nnamespace SF19Tables { " + " ".join(extra_defs) + " }\n"
    assert old_end in t
    t = t.replace(old_end, new_end, 1)
    psqt_c.write_text(t)

    # 2. Patch pawns.h & pawns.cpp (96B Entry without R2_POS_34, 112B with R2_POS_34 — ZERO material.cpp changes!)
    ph_p = dst / "src" / "pawns.h"
    pt = ph_p.read_text()
    extra_getters = "  Score pawn_score(Color c) const { return scores[c]; }\n  Score king_extra(Color c, int oppQ) const { return kingExtra[c][oppQ]; }"
    if has_r2pos:
        extra_getters += "\n  Bitboard r2_pass(Color c) const { return r2Pass[c]; }\n  uint8_t r2_files(Color c) const { return r2Files[c]; }\n  uint8_t r2_outpass(Color c) const { return r2OutPass[c]; }"
    pt = pt.replace("  Score pawn_score(Color c) const { return scores[c]; }", extra_getters, 1)
    if has_r2pos:
        old_fields = "  Square kingSquares[COLOR_NB];\n  Score kingSafety[COLOR_NB];\n  int castlingRights[COLOR_NB];\n  int blockedCount;"
        new_fields = (
            "  Bitboard r2Pass[COLOR_NB];\n"
            "  Score kingSafety[COLOR_NB];\n"
            "  Score kingExtra[COLOR_NB][2];\n"
            "  uint8_t kingSquares[COLOR_NB];\n"
            "  uint8_t castlingRights[COLOR_NB];\n"
            "  uint8_t r2Files[COLOR_NB];\n"
            "  uint8_t r2OutPass[COLOR_NB];\n"
            "  int blockedCount;"
        )
        assert old_fields in pt
        pt = pt.replace(old_fields, new_fields, 1)
    else:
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

    pp_and_r2 = """
  for (int c = 0; c < 2; ++c) {
      Color us = Color(c), them = ~us;
      int our_sq[8], our_n = 0, opp_sq[8], opp_n = 0;
      Bitboard p1 = pos.pieces(us, PAWN), p2 = pos.pieces(them, PAWN);
      while (p1 && our_n < 8) our_sq[our_n++] = int(relative_square(us, pop_lsb(p1)));
      while (p2 && opp_n < 8) opp_sq[opp_n++] = int(relative_square(us, pop_lsb(p2)));
      Score pp = SCORE_ZERO;
      for (int i = 0; i < our_n; ++i) {
          int s1 = our_sq[i];
          const int16_t* ownRow = SF19Tables::OwnPairSlot[s1];
          const int16_t* oppRow = SF19Tables::OppPairSlot[s1];
          for (int j = i + 1; j < our_n; ++j) {
              int16_t sl = ownRow[our_sq[j]];
              if (sl >= 0) pp += SF19Tables::PawnPairsTable[sl];
          }
          for (int j = 0; j < opp_n; ++j) {
              int16_t sl = oppRow[opp_sq[j]];
              if (sl >= 0) pp += SF19Tables::PawnPairsTable[sl];
          }
      }
      e->scores[us] += pp;
  }
"""
    if has_r2pos:
        pp_and_r2 += """
  {
      uint8_t focc[2] = {0, 0};
      for (int c = 0; c < 2; ++c) {
          Bitboard myP = pos.pieces(Color(c), PAWN);
          int isl = 0; bool in_isl = false;
          for (int f = 0; f < 8; ++f) {
              bool h = (myP & (FileABB << f)) != 0;
              if (h) focc[c] |= uint8_t(1u << f);
              if (h && !in_isl) { isl++; in_isl = true; }
              else if (!h) in_isl = false;
          }
          e->r2Files[c] = focc[c];
          if (isl >= 1 && isl <= 5) e->scores[c] += SF19Tables::R2PosTable[isl - 1];
      }
      for (int c = 0; c < 2; ++c) {
          Color us = Color(c), them = ~us;
          Bitboard myP = pos.pieces(us, PAWN), opP = pos.pieces(them, PAWN);
          Bitboard passBB = 0, tmp = myP;
          while (tmp) {
              Square s = pop_lsb(tmp);
              if (!(opP & passed_pawn_span(us, s))) passBB |= s;
          }
          e->r2Pass[c] = passBB;
          Bitboard myPAtk = e->pawnAttacks[us];
          uint8_t opF = focc[c ^ 1];
          uint8_t out_pass = 0;
          Score r2p = SCORE_ZERO;
          tmp = passBB;
          while (tmp) {
              Square s = pop_lsb(tmp);
              int f = int(file_of(s));
              int rr = int(relative_rank(us, s));
              if (rr >= 1 && rr <= 6) {
                  if (passBB & adjacent_files_bb(s)) r2p += SF19Tables::R2PosTable[5 + (rr - 1)];
                  if (myPAtk & s)                    r2p += SF19Tables::R2PosTable[11 + (rr - 1)];
              }
              if ((f <= 1 && !(opF & 0x07)) || (f >= 6 && !(opF & 0xE0))) out_pass++;
          }
          e->r2OutPass[c] = out_pass;
          e->scores[c] += r2p;
      }
  }
"""
    old_pe = "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n\n  return e;"
    assert old_pe in pt
    pt = pt.replace(old_pe, "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n" + pp_and_r2 + "\n  return e;", 1)

    pt = pt.replace("  Score shelter = evaluate_shelter<Us>(pos, ksq);",
                    "  kingExtra[Us][0] = kingExtra[Us][1] = SCORE_ZERO;\n  Score shelter = evaluate_shelter<Us>(pos, ksq);", 1)
    old_sh = "      int d = edge_distance(f);\n      bonus += make_score(ShelterStrength[d][ourRank], 0);"
    if has_sh2dq:
        new_sh = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);
      if (ksq == pos.square<KING>(Us)) {
          int rel_idx = (file_of(ksq) >= FILE_E) ? (int(center) + 1 - int(f)) : (int(f) - (int(center) - 1));
          int idx = rel_idx * 49 + std::min(ourRank, 6) * 7 + std::min(theirRank, 6);
          const_cast<Entry*>(this)->kingExtra[Us][0] += SF19Tables::Shelter2DQTable[idx];
          const_cast<Entry*>(this)->kingExtra[Us][1] += SF19Tables::Shelter2DQTable[147 + idx];
      }"""
    else:
        new_sh = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);
      if (ksq == pos.square<KING>(Us)) {
          int rel_idx = (file_of(ksq) >= FILE_E) ? (int(center) + 1 - int(f)) : (int(f) - (int(center) - 1));
          Score sh2 = SF19Tables::Shelter2DTable[rel_idx * 49 + std::min(ourRank, 6) * 7 + std::min(theirRank, 6)];
          const_cast<Entry*>(this)->kingExtra[Us][0] += sh2;
          const_cast<Entry*>(this)->kingExtra[Us][1] += sh2;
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
    if has_r2pos:
        kb_p += """
  {
      bool canOO  = pos.can_castle(Us & KING_SIDE);
      bool canOOO = pos.can_castle(Us & QUEEN_SIDE);
      if (canOO)  kingExtra[Us][1] += SF19Tables::R2PosTable[20];
      if (canOOO) kingExtra[Us][1] += SF19Tables::R2PosTable[21];
      int rksq = int(relative_square(Us, ksq));
      if (!canOO && !canOOO && (rksq >> 3) == 0 && (rksq & 7) >= 3 && (rksq & 7) <= 5)
          kingExtra[Us][1] += SF19Tables::R2PosTable[22];
  }
"""
    pt = pt.replace("  return shelter - make_score(0, 16 * minPawnDist);", kb_p + "  return shelter - make_score(0, 16 * minPawnDist);", 1)
    pc_p.write_text(pt)

    # 3. Patch evaluate.cpp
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

    if hw == "kacc20":
        pre_lazy = """    {
        int wk = int(pos.square<KING>(WHITE)), wf = (wk & 7) >= 4 ? 1 : 0;
        int wz = SF19Tables::king_zone(wk ^ (wf * 7));
        int bk = int(flip_rank(pos.square<KING>(BLACK))), bf = (bk & 7) >= 4 ? 1 : 0;
        int bz = SF19Tables::king_zone(bk ^ (bf * 7));
        score += Score(pos.kacc_at(wz * 2 + wf)) - Score(pos.kacc_at(8 + bz * 2 + bf));
        if (!pos.count<QUEEN>()) score += Score(pos.kacc_at(16));
        int openNum = std::clamp(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>() - 16, 0, 8);
        if (openNum) {
            Score os = Score(pos.kacc_at(17));
            score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
        }
        if (pos.count<ALL_PIECES>() <= 12)
            score += Score(pos.kacc_at(18));
        int closedNum = std::clamp(pos.count<PAWN>() - 8, 0, 8);
        if (closedNum) {
            Score cs = Score(pos.kacc_at(19));
            score += make_score(mg_value(cs) * closedNum / 8, eg_value(cs) * closedNum / 8);
        }
    }
"""
    else:
        pre_lazy = """    score += pos.kpsq_diff();
    if (!pos.count<QUEEN>()) score += Score(pos.phase_psq(0));
    {
        int openNum = std::clamp(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>() - 16, 0, 8);
        if (openNum) {
            Score os = Score(pos.phase_psq(1));
            score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
        }
        if (pos.count<ALL_PIECES>() <= 12)
            score += Score(pos.phase_psq(2));
        int closedNum = std::clamp(pos.count<PAWN>() - 8, 0, 8);
        if (closedNum) {
            Score cs = Score(pos.phase_psq(3));
            score += make_score(mg_value(cs) * closedNum / 8, eg_value(cs) * closedNum / 8);
        }
    }
"""
    old_init_s = "    Score score = pos.psq_score() + me->imbalance();"
    assert old_init_s in et
    et = et.replace(old_init_s, old_init_s + "\n" + pre_lazy, 1)

    post_king = ["""    score += pe->king_extra(WHITE, pos.count<QUEEN>(BLACK) > 0) - pe->king_extra(BLACK, pos.count<QUEEN>(WHITE) > 0);
    {
        auto box_pcs = [&](Color us) -> Score {
            Square ksq = pos.square<KING>(us);
            Bitboard near = (pos.pieces() ^ pos.pieces(PAWN, KING)) & SF19Tables::KBoxMask[us][ksq];
            if (!near) return SCORE_ZERO;
            int oppQ = pos.count<QUEEN>(~us) > 0 ? 1 : 0;
            const uint8_t* cmap = SF19Tables::KBoxCell[us][ksq];
            const Score (*pcTbl)[25] = SF19Tables::KboxQByPc[oppQ][us];
            Score sc = SCORE_ZERO;
            while (near) { Square sq = pop_lsb(near); sc += pcTbl[pos.piece_on(sq)][cmap[sq]]; }
            return sc;
        };
        score += box_pcs(WHITE) - box_pcs(BLACK);
    }
    {
        int wk = int(pos.square<KING>(WHITE)), bk = int(pos.square<KING>(BLACK));
        int wf = (wk & 7) >= 4 ? 7 : 0, bf = (bk & 7) >= 4 ? 7 : 0;
        int sameFlank = (wf == bf) ? 1 : 0;
        int kzW = SF19Tables::king_zone_4(wk ^ wf);
        int kzB = SF19Tables::king_zone_4((bk ^ 56) ^ bf);
        int df = std::abs((wk & 7) - (bk & 7));
        int drW = (bk >> 3) - (wk >> 3) + 7;
        int drB = ((wk ^ 56) >> 3) - ((bk ^ 56) >> 3) + 7;
        score += SF19Tables::KKCastleTable[df * 15 + drW]
               + SF19Tables::KKCastleTable[120 + (kzW * 4 + kzB) * 2 + sameFlank]
               - SF19Tables::KKCastleTable[df * 15 + drB]
               - SF19Tables::KKCastleTable[120 + (kzB * 4 + kzW) * 2 + sameFlank];
    }
    {
        int units = std::min(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>(), 24);
        int qcnt = pos.count<QUEEN>();
        int qbk = (qcnt >= 2) ? 0 : (qcnt == 1 ? 1 : (units >= 6 ? 2 : 3));
        int wk = int(pos.square<KING>(WHITE)), bk = int(flip_rank(pos.square<KING>(BLACK)));
        int wf = wk & 7, bf = bk & 7;
        score += SF19Tables::KingSqQTable[qbk * 32 + (wk >> 3) * 4 + (wf < 4 ? wf : 7 - wf)]
               - SF19Tables::KingSqQTable[qbk * 32 + (bk >> 3) * 4 + (bf < 4 ? bf : 7 - bf)];
    }
"""]
    if has_r2pos:
        post_king.append("""    {
        int outDiff = int(pe->r2_outpass(WHITE)) - int(pe->r2_outpass(BLACK));
        if (outDiff)
            score += SF19Tables::R2PosTable[17 + (pos.count<QUEEN>() > 0)] * outDiff;

        constexpr Bitboard QWing = FileABB | FileBBB | FileCBB;
        constexpr Bitboard KWing = FileFBB | FileGBB | FileHBB;
        auto r2_side = [&](Color us) -> Score {
            Color them = ~us;
            Score sc = SCORE_ZERO;
            Square eksq = pos.square<KING>(them);
            Bitboard wing = (file_of(eksq) >= FILE_E) ? QWing : KWing;
            if (popcount(pos.pieces(us, PAWN) & wing) > popcount(pos.pieces(them, PAWN) & wing))
                sc += SF19Tables::R2PosTable[19];

            Bitboard semiOwn = SF19Tables::FilesBB[uint8_t(~pe->r2_files(us))];
            Bitboard kfile = file_bb(eksq), kadj = adjacent_files_bb(eksq);
            Bitboard myR = pos.pieces(us, ROOK), myQ = pos.pieces(us, QUEEN);
            if (myR & kfile & semiOwn) sc += SF19Tables::R2PosTable[23];
            if (myR & kadj  & semiOwn) sc += SF19Tables::R2PosTable[24];
            if (myQ & kfile & semiOwn) sc += SF19Tables::R2PosTable[25];
            if (myQ & kadj  & semiOwn) sc += SF19Tables::R2PosTable[26];

            Bitboard pb = pe->r2_pass(us);
            if (pb) {
                Bitboard oppR = pos.pieces(them, ROOK);
                Bitboard oppN = pos.pieces(them, KNIGHT);
                while (pb) {
                    Square s = pop_lsb(pb);
                    Bitboard behind = forward_file_bb(them, s);
                    if (behind & myR)  sc += SF19Tables::R2PosTable[27];
                    if (behind & oppR) sc -= SF19Tables::R2PosTable[28];
                    if (oppN & (s + pawn_push(us))) sc -= SF19Tables::R2PosTable[33];
                }
            }

            Bitboard r7 = (us == WHITE) ? Rank7BB : Rank2BB;
            Bitboard r8 = (us == WHITE) ? Rank8BB : Rank1BB;
            Bitboard rks7 = myR & r7;
            if (rks7 && ((pos.pieces(them, KING) & r8) || (pos.pieces(them, PAWN) & r7)))
                sc += SF19Tables::R2PosTable[29] * popcount(rks7);

            if (pos.count<ROOK>(us) >= 2) {
                Bitboard rks = myR & semiOwn;
                if (more_than_one(rks)) {
                    uint8_t seen = 0, fired = 0;
                    while (rks) {
                        uint8_t bit = uint8_t(1u << file_of(pop_lsb(rks)));
                        if ((seen & bit) && !(fired & bit)) {
                            sc += SF19Tables::R2PosTable[30];
                            fired |= bit;
                        }
                        seen |= bit;
                    }
                }
            }

            if (pos.count<BISHOP>(us) == 1) {
                Bitboard cmask = (pos.pieces(us, BISHOP) & DarkSquares) ? DarkSquares : ~DarkSquares;
                int d1 = popcount(pos.pieces(us, PAWN) & cmask) - 3;
                int d2 = popcount(pos.pieces(them, PAWN) & cmask) - 3;
                Score s31 = SF19Tables::R2PosTable[31], s32 = SF19Tables::R2PosTable[32];
                sc += make_score((mg_value(s31) * d1 + mg_value(s32) * d2) / 4,
                                 (eg_value(s31) * d1 + eg_value(s32) * d2) / 4);
            }
            return sc;
        };
        score += r2_side(WHITE) - r2_side(BLACK);
    }
""")
    old_ak = "    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();"
    assert old_ak in et
    et = et.replace(old_ak, old_ak + "\n" + "".join(post_king), 1)
    ev_p.write_text(et)

    meta["train_mask"] = f"0x{mask:08x}"
    meta["scale"] = scale
    meta["weight_file"] = str(weight_path.name)
    return meta


CANDIDATES = [
    # 1. Exact 4Z champ (zero-branch kacc20 = 0.895x NPS!) upgraded to 1.2M corpus_v6 + Hierarchical Folding + SH2DQ!
    ("w7_h4z_kacc_72",      "h4z_shq_v6.bin",        0.72, "kacc20"),
    ("w7_h4z_kacc_66",      "h4z_shq_v6.bin",        0.66, "kacc20"),
    # 2. Same 4Z + pure positional R2_POS_34 (zero material drift!) on fast kacc20!
    ("w7_h4z_r2pos_72",     "h4z_shq_r2pos_v6.bin",  0.72, "kacc20"),
    ("w7_h4z_r2pos_66",     "h4z_shq_r2pos_v6.bin",  0.66, "kacc20"),
    # 3. Hierarchical 8Z (non-Q-split, 16 buckets = 64 KB!) on Cache-Line-0 Lazy StateInfo!
    ("w7_h8z_cl0_72",       "h8z_shq_v6.bin",        0.72, "cl0_lazy"),
    ("w7_h8z_r2pos_72",     "h8z_shq_r2pos_v6.bin",  0.72, "cl0_lazy"),
    # 4. Full Hierarchical 8Z_QSPLIT (1Z+4Z+4ZQ+8Z+8ZQ folded into 1 table!) on Cache-Line-0 Lazy StateInfo!
    ("w7_h8zq_cl0_72",      "h8zq_shq_v6.bin",       0.72, "cl0_lazy"),
    ("w7_h8zq_r2pos_72",    "h8zq_shq_r2pos_v6.bin", 0.72, "cl0_lazy"),
    ("w7_h8zq_r2pos_66",    "h8zq_shq_r2pos_v6.bin", 0.66, "cl0_lazy"),
    # 5. Cache-Line-0 Lazy StateInfo speed check on exact same h4z_shq_v6 weights as w7_h4z_kacc_72!
    ("w7_h4z_cl0_72",       "h4z_shq_v6.bin",        0.72, "cl0_lazy"),
]


def main() -> None:
    wdir = HERE / "analysis" / "w7_weights"
    manifest = {}
    for name, wfile, sc, hw in CANDIDATES:
        dst = HERE / "trees" / name
        meta = patch_tree(dst, name, wdir / wfile, sc, hw=hw)
        manifest[name] = meta
        print(
            f"Built {name:20s}: hw={hw:8s} kpsq={meta['kpsq_fam']:14s} buckets={meta['kpsq_nbuckets']:2d} "
            f"sh2dq={int(meta['has_sh2dq'])} r2pos={int(meta['has_r2pos'])} "
            f"total={meta['total_scores']:5d} new={meta['new_scores']:5d} sc={sc}"
        )
    (HERE / "analysis" / "w7_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote analysis/w7_manifest.json")


if __name__ == "__main__":
    main()
