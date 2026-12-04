"""Generate ultra-fast, zero-drift Wave 3 Stockfish 16 + T3254 candidate trees.

Major Wave 3 upgrades over Wave 2:
  1. Drops toxic MAT_QUAD (mean -6.15 MG / +13.36 EG drift) & slow ATK_HARMONY (48 popcounts).
  2. Trained on 650,000-position DAgger Round-3 corpus (corpus_v3) with phantom-capture-free sq_d9 / actual_d9 targets.
  3. Supports 1-cache-line kacc[16] (KPSQ_4Z), KPSQ_3Z_QSPLIT (3 king zones x 2 enemy-queen states), and PSQT_4PHASE (4 material buckets).
  4. 3x faster KBOX_5x5 via precomputed 8 KB KBoxCell[2][64][64] + 3.2 KB KboxByPc[2][PIECE_NB][25] (3 instructions/piece!).
  5. 4x faster PAWN_PAIRS via precomputed 16 KB OwnPairSlot[64][64] & OppPairSlot[64][64] (only touched on pawn hash misses!).
  6. Ultra-fast sparse F18 COORD_MATRIX (skips near-zero weights & guards every pair with `if (Bitboard hit = epcs & atk)`).
  7. Zero-loop F19 STRAT_12 (SafeMob + Tarrasch rook-behind-passer + protected passer + knight blockade + batteries + opp-castle attack).
  8. Exact kd>100 gated F22 KD_CAL_14 inside Evaluation::king() (0 extra bitboards, tested in clean A/B).
Zero neural weights copied. Every table size is explicitly documented in sf19_tables.h and w3_manifest.json.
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
    41, 152, 128, 64, 16, 206, 24, 36, 100, 12, 3648, 832, 14,
]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
    "EXISTING_TABLES", "ATK_HARMONY", "MAT_QUAD_ONLY", "COORD_MATRIX", "STRAT_12",
    "KPSQ_3Z_QSPLIT", "PSQT_4PHASE", "KD_CAL_14",
]


def load_weights(path: Path, scale: float = 1.0) -> tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]:
    raw = path.read_bytes()
    mask, D = struct.unpack_from("<II", raw, 0)
    vals = np.frombuffer(raw, dtype=np.float32, offset=8)
    assert len(vals) == 2 * D, f"size mismatch in {path}: {len(vals)} != {2*D}"
    w_mg = np.rint(vals[:D] * scale).astype(np.int32)
    w_eg = np.rint(vals[D:] * scale).astype(np.int32)
    fams = {}
    off = 0
    for i, sz in enumerate(FAM_SIZES):
        if mask & (1 << i):
            fams[i] = (w_mg[off : off + sz].copy(), w_eg[off : off + sz].copy())
            off += sz
    assert off == D, f"off {off} != D {D}"
    return mask, fams


def fmt_score_array(name: str, mg: np.ndarray, eg: np.ndarray, per_line: int = 8) -> str:
    lines = [f"constexpr Score {name}[{len(mg)}] = {{"]
    for i in range(0, len(mg), per_line):
        chunk = ", ".join(f"S({int(mg[j]):4d},{int(eg[j]):4d})" for j in range(i, min(i + per_line, len(mg))))
        comma = "," if i + per_line < len(mg) else ""
        lines.append(f"  {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def build_sparse_coord_code(cmg: np.ndarray, ceg: np.ndarray, thresh: int = 4) -> tuple[str, int]:
    """Emit fast guarded C++ for F18 COORD_MATRIX, skipping tiny entries (|mg|<thresh && |eg|<thresh)."""
    lines = [
        "    {",
        "        auto coord_side = [&](Color us) -> Score {",
        "            Color them = ~us;",
        "            Score sc = SCORE_ZERO;",
        "            Bitboard ePDef = attackedBy[them][PAWN];",
    ]
    n_active = 0
    # 0..29: DefendedBy[d=0..5][t=0..4]
    for d in range(6):
        terms = []
        for t in range(5):
            idx = d * 5 + t
            if abs(int(cmg[idx])) >= thresh or abs(int(ceg[idx])) >= thresh:
                terms.append((t, idx))
        if terms:
            lines.append(f"            {{ Bitboard atk = attackedBy[us][PieceType({d+1})];")
            for t, idx in terms:
                lines.append(f"              if (Bitboard h = pos.pieces(us, PieceType({t+1})) & atk) sc += SF19Tables::CoordTable[{idx}] * popcount(h);")
                n_active += 1
            lines.append("            }")
    # 30..89: AttackedBy[a=0..5][t=0..4] split by ePDef
    for a in range(6):
        pairs = []
        for t in range(5):
            i0, i1 = 30 + a * 5 + t, 60 + a * 5 + t
            a0 = abs(int(cmg[i0])) >= thresh or abs(int(ceg[i0])) >= thresh
            a1 = abs(int(cmg[i1])) >= thresh or abs(int(ceg[i1])) >= thresh
            if a0 or a1:
                pairs.append((t, i0 if a0 else -1, i1 if a1 else -1))
        if pairs:
            lines.append(f"            {{ Bitboard atk = attackedBy[us][PieceType({a+1})];")
            for t, i0, i1 in pairs:
                lines.append(f"              if (Bitboard h = pos.pieces(them, PieceType({t+1})) & atk) {{")
                if i0 >= 0:
                    lines.append(f"                  if (Bitboard h0 = h & ~ePDef) sc += SF19Tables::CoordTable[{i0}] * popcount(h0);")
                    n_active += 1
                if i1 >= 0:
                    lines.append(f"                  if (Bitboard h1 = h & ePDef) sc += SF19Tables::CoordTable[{i1}] * popcount(h1);")
                    n_active += 1
                lines.append("              }")
            lines.append("            }")
    # 90..94: OverloadedEnemy[0..4]
    ovl_terms = [(t, 90 + t) for t in range(5) if abs(int(cmg[90 + t])) >= thresh or abs(int(ceg[90 + t])) >= thresh]
    if ovl_terms:
        lines.append("            if (Bitboard ovl = attackedBy2[us] & ~attackedBy2[them]) {")
        for t, idx in ovl_terms:
            lines.append(f"                if (Bitboard h = pos.pieces(them, PieceType({t+1})) & ovl) sc += SF19Tables::CoordTable[{idx}] * popcount(h);")
            n_active += 1
        lines.append("            }")
    # 95..99: DoubleDefendedOwn[0..4]
    dbl_terms = [(t, 95 + t) for t in range(5) if abs(int(cmg[95 + t])) >= thresh or abs(int(ceg[95 + t])) >= thresh]
    if dbl_terms:
        lines.append("            if (Bitboard d2 = attackedBy2[us]) {")
        for t, idx in dbl_terms:
            lines.append(f"                if (Bitboard h = pos.pieces(us, PieceType({t+1})) & d2) sc += SF19Tables::CoordTable[{idx}] * popcount(h);")
            n_active += 1
        lines.append("            }")
    lines.append("            return sc;")
    lines.append("        };")
    lines.append("        score += coord_side(WHITE) - coord_side(BLACK);")
    lines.append("    }")
    return "\n".join(lines) + "\n", n_active


def build_header(cand_name: str, mask: int, fams: dict[int, tuple[np.ndarray, np.ndarray]], scale: float) -> tuple[str, dict]:
    has_base = 0 in fams
    has_qsplit = 20 in fams
    kpsq_fam = 20 if has_qsplit else (3 if 3 in fams else (2 if 2 in fams else (4 if 4 in fams else (1 if 1 in fams else -1))))
    kpsq_zones = {1: 1, 2: 3, 3: 4, 4: 6, 20: 6}.get(kpsq_fam, 0)  # QSPLIT has 3*2=6 effective zones!
    has_kbox = 5 in fams
    has_ppairs = 6 in fams
    has_sh2d = 7 in fams
    has_qless = 8 in fams
    has_open = 9 in fams
    has_kk = 11 in fams
    has_kingq = 12 in fams
    has_exist = 15 in fams
    has_coord = 18 in fams
    has_strat = 19 in fams
    has_phase4 = 21 in fams
    has_kdcal = 22 in fams

    # SIMD kacc slot layout (always multiple of 4 for 128-bit SSE4.1 vectors)
    cur_slot = 4 * kpsq_zones
    qless_slot = cur_slot if has_qless else -1
    if has_qless:
        cur_slot += 1
    open_slot = cur_slot if has_open else -1
    if has_open:
        cur_slot += 1
    phase4_slot = cur_slot if has_phase4 else -1
    if has_phase4:
        cur_slot += 4
    kacc_n = ((cur_slot + 3) // 4) * 4 if cur_slot > 0 else 0

    table_sizes = {}
    new_scores = 0
    for fid, (m, e) in fams.items():
        table_sizes[FAM_NAMES[fid]] = len(m)
        if fid == 15:
            new_scores += 66
        elif fid not in (0, 10, 17):
            new_scores += len(m)

    parts = []
    parts.append(f"""// Auto-generated readable SF19-distilled classical tables for Wave 3 candidate: {cand_name}
// Mask: 0x{mask:06x}, scale={scale:.2f}, total table Scores={sum(table_sizes.values())} (new={new_scores}), SIMD kacc_n={kacc_n}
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

constexpr int  KPSQ_ZONES  = {kpsq_zones};
constexpr bool KPSQ_QSPLIT = {"true" if has_qsplit else "false"};
constexpr int  KACC_N      = {kacc_n};
constexpr int  QLESS_SLOT  = {qless_slot};
constexpr int  OPEN_SLOT   = {open_slot};
constexpr int  PHASE4_SLOT = {phase4_slot};

inline int king_zone_3(int mk) {{
    int r = mk >> 3, f = mk & 7;
    return r >= 2 ? 2 : (f == 3 ? 1 : 0);
}}

inline int king_zone_4(int mk) {{
    int r = mk >> 3, f = mk & 7;
    return r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0));
}}

inline int king_zone(int mk) {{
    int r = mk >> 3, f = mk & 7;
    if constexpr (KPSQ_QSPLIT) {{ return king_zone_3(mk); }}
    else if constexpr (KPSQ_ZONES == 1) {{ (void)r; (void)f; return 0; }}
    else if constexpr (KPSQ_ZONES == 3) {{ return king_zone_3(mk); }}
    else if constexpr (KPSQ_ZONES == 4) {{ return king_zone_4(mk); }}
    else if constexpr (KPSQ_ZONES == 6) {{ return r >= 4 ? 5 : (r >= 2 ? 4 : (f == 3 ? 3 : (f == 2 ? 2 : (r == 1 ? 1 : 0)))); }}
    return 0;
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
""")

    if has_base:
        parts.append(fmt_score_array("BasePsqtDelta", *fams[0]))
    if kpsq_fam >= 0:
        parts.append(fmt_score_array("KpsqTable", *fams[kpsq_fam]))
    if has_kbox:
        parts.append(fmt_score_array("KboxTable", *fams[5]))
        parts.append("extern Bitboard KBoxMask[COLOR_NB][SQUARE_NB];")
        parts.append("extern uint8_t  KBoxCell[COLOR_NB][SQUARE_NB][SQUARE_NB];")
        parts.append("extern Score    KboxByPc[COLOR_NB][PIECE_NB][25];\n")
    if has_ppairs:
        parts.append(fmt_score_array("PawnPairsTable", *fams[6]))
        parts.append("extern int16_t OwnPairSlot[64][64];")
        parts.append("extern int16_t OppPairSlot[64][64];\n")
    if has_sh2d:
        parts.append(fmt_score_array("Shelter2DTable", *fams[7]))
    if has_qless:
        parts.append(fmt_score_array("QlessPsqtTable", *fams[8]))
    if has_open:
        parts.append(fmt_score_array("OpenPsqtTable", *fams[9]))
    if has_phase4:
        parts.append(fmt_score_array("Phase4PsqtTable", *fams[21]))
    if has_kk:
        parts.append(fmt_score_array("KKCastleTable", *fams[11]))
    if has_kingq:
        parts.append(fmt_score_array("KingSqQTable", *fams[12]))
    if has_exist:
        parts.append(fmt_score_array("ExistDelta", *fams[15]))
    if has_coord:
        parts.append(fmt_score_array("CoordTable", *fams[18]))
    if has_strat:
        parts.append(fmt_score_array("StratTable", *fams[19]))
    if has_kdcal:
        parts.append(fmt_score_array("KDCalTable", *fams[22]))

    parts.append("""
#undef S
} // namespace Stockfish::SF19Tables

#endif // SF19_TABLES_H_INCLUDED
""")
    return "\n".join(parts), {
        "table_sizes": table_sizes,
        "total_scores": sum(table_sizes.values()),
        "new_scores": new_scores,
        "kacc_n": kacc_n,
        "kpsq_zones": kpsq_zones,
        "has_qsplit": has_qsplit,
    }


def patch_tree(dst: Path, cand_name: str, weight_path: Path, scale: float, coord_thresh: int = 4) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE_TREE, dst)
    mask, fams = load_weights(weight_path, scale=scale)
    hdr, meta = build_header(cand_name, mask, fams, scale)
    (dst / "src" / "sf19_tables.h").write_text(hdr)

    has_base = 0 in fams
    kpsq_zones = meta["kpsq_zones"]
    has_qsplit = meta["has_qsplit"]
    kacc_n = meta["kacc_n"]
    has_kbox = 5 in fams
    has_ppairs = 6 in fams
    has_sh2d = 7 in fams
    has_qless = 8 in fams
    has_open = 9 in fams
    has_kk = 11 in fams
    has_kingq = 12 in fams
    has_exist = 15 in fams
    has_coord = 18 in fams
    has_strat = 19 in fams
    has_phase4 = 21 in fams
    has_kdcal = 22 in fams

    # 1. Patch psqt.h, psqt.cpp, position.h
    if has_base or kacc_n > 0 or has_kbox or has_ppairs:
        psqt_h = dst / "src" / "psqt.h"
        t = psqt_h.read_text()
        if kacc_n > 0:
            t = t.replace(
                "extern Score psq[PIECE_NB][SQUARE_NB];",
                f"extern Score psq[PIECE_NB][SQUARE_NB];\n  alignas(64) extern int32_t kacc[PIECE_NB][SQUARE_NB][{kacc_n}];",
                1,
            )
            psqt_h.write_text(t)

        psqt_c = dst / "src" / "psqt.cpp"
        t = psqt_c.read_text()
        t = t.replace('#include "types.h"', '#include "types.h"\n#include "sf19_tables.h"', 1)
        if kacc_n > 0:
            t = t.replace(
                "Score psq[PIECE_NB][SQUARE_NB];",
                f"Score psq[PIECE_NB][SQUARE_NB];\nalignas(64) int32_t kacc[PIECE_NB][SQUARE_NB][{kacc_n}];",
                1,
            )
        if has_base:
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

        init_tail = []
        if kacc_n > 0:
            init_tail.append("""
  std::memset(kacc, 0, sizeof(kacc));
  for (int c = 0; c < 2; ++c) {
      for (int pt0 = 0; pt0 < 6; ++pt0) {
          Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
          for (int s = 0; s < 64; ++s) {
              int rs_w = s;
              int rs_b = s ^ 56;
""")
            if kpsq_zones > 0:
                init_tail.append(f"""              if (pt0 < 5) {{
                  for (int z = 0; z < {kpsq_zones}; ++z) {{
                      for (int fl = 0; fl < 2; ++fl) {{
                          int slW = SF19Tables::kpsq_slot(c == 0 ? 0 : 1, pt0, rs_w ^ (fl * 7));
                          if (slW >= 0) kacc[pc][s][z * 2 + fl] = int32_t(SF19Tables::KpsqTable[z * 608 + slW]);
                          int slB = SF19Tables::kpsq_slot(c == 1 ? 0 : 1, pt0, rs_b ^ (fl * 7));
                          if (slB >= 0) kacc[pc][s][{2 * kpsq_zones} + z * 2 + fl] = int32_t(SF19Tables::KpsqTable[z * 608 + slB]);
                      }}
                  }}
              }}
""")
            if has_qless:
                init_tail.append("""              {
                  int sl = SF19Tables::base_psqt_slot(pt0, c == 0 ? rs_w : rs_b);
                  if (sl >= 0) {
                      Score sc = SF19Tables::QlessPsqtTable[sl];
                      kacc[pc][s][SF19Tables::QLESS_SLOT] = int32_t(c == 0 ? sc : -sc);
                  }
              }
""")
            if has_open:
                init_tail.append("""              {
                  int sl = SF19Tables::base_psqt_slot(pt0, c == 0 ? rs_w : rs_b);
                  if (sl >= 0) {
                      Score sc = SF19Tables::OpenPsqtTable[sl];
                      kacc[pc][s][SF19Tables::OPEN_SLOT] = int32_t(c == 0 ? sc : -sc);
                  }
              }
""")
            if has_phase4:
                init_tail.append("""              {
                  int sl = SF19Tables::base_psqt_slot(pt0, c == 0 ? rs_w : rs_b);
                  if (sl >= 0) {
                      for (int pb = 0; pb < 4; ++pb) {
                          Score sc = SF19Tables::Phase4PsqtTable[pb * 208 + sl];
                          kacc[pc][s][SF19Tables::PHASE4_SLOT + pb] = int32_t(c == 0 ? sc : -sc);
                      }
                  }
              }
""")
            init_tail.append("""          }
      }
  }
""")
        if has_kbox:
            init_tail.append("""
  std::memset(SF19Tables::KBoxCell, 0, sizeof(SF19Tables::KBoxCell));
  std::memset(SF19Tables::KboxByPc, 0, sizeof(SF19Tables::KboxByPc));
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
      for (int pc_c = 0; pc_c < 2; ++pc_c) {
          for (int pt = 1; pt <= 5; ++pt) {
              Piece pc = make_piece(Color(pc_c), PieceType(pt));
              int base = (pc_c == c ? 0 : 125) + (pt - 1) * 25;
              for (int cell = 0; cell < 25; ++cell)
                  SF19Tables::KboxByPc[c][pc][cell] = SF19Tables::KboxTable[base + cell];
          }
      }
  }
""")
        if has_ppairs:
            init_tail.append("""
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
""")
        if init_tail:
            t = t.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>', 1)
            old_end = "  }\n}\n\n} // namespace PSQT"
            extra_defs = []
            if has_kbox:
                extra_defs.append("Bitboard KBoxMask[COLOR_NB][SQUARE_NB]; uint8_t KBoxCell[COLOR_NB][SQUARE_NB][SQUARE_NB]; Score KboxByPc[COLOR_NB][PIECE_NB][25];")
            if has_ppairs:
                extra_defs.append("int16_t OwnPairSlot[64][64]; int16_t OppPairSlot[64][64];")
            new_end = "  }\n" + "".join(init_tail) + "}\n\n} // namespace PSQT"
            if extra_defs:
                new_end += "\nnamespace SF19Tables { " + " ".join(extra_defs) + " }\n"
            assert old_end in t
            t = t.replace(old_end, new_end, 1)
        psqt_c.write_text(t)

        if kacc_n > 0:
            pos_h = dst / "src" / "position.h"
            pt = pos_h.read_text()
            pt = pt.replace(
                '#include "psqt.h"',
                '#include "psqt.h"\n#ifdef __SSE2__\n#include <emmintrin.h>\n#endif',
                1,
            )
            pt = pt.replace(
                "  Score psq_score() const;",
                "  Score psq_score() const;\n  int32_t kacc_at(int i) const { return kacc[i]; }",
                1,
            )
            pt = pt.replace(
                "  Score psq;",
                f"  Score psq;\n  alignas(64) int32_t kacc[{kacc_n}];",
                1,
            )
            nvec = kacc_n // 4
            add_code = f"""  psq += PSQT::psq[pc][s];
#ifdef __SSE2__
  for (int i = 0; i < {nvec}; ++i) {{
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][s][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_add_epi32(a, b));
  }}
#else
  for (int i = 0; i < {kacc_n}; ++i) kacc[i] += PSQT::kacc[pc][s][i];
#endif"""
            sub_code = f"""  psq -= PSQT::psq[pc][s];
#ifdef __SSE2__
  for (int i = 0; i < {nvec}; ++i) {{
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][s][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_sub_epi32(a, b));
  }}
#else
  for (int i = 0; i < {kacc_n}; ++i) kacc[i] -= PSQT::kacc[pc][s][i];
#endif"""
            mov_code = f"""  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];
#ifdef __SSE2__
  for (int i = 0; i < {nvec}; ++i) {{
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kacc[i * 4]));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][to][i * 4]));
      __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&PSQT::kacc[pc][from][i * 4]));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&kacc[i * 4]), _mm_add_epi32(a, _mm_sub_epi32(b, c)));
  }}
#else
  for (int i = 0; i < {kacc_n}; ++i) kacc[i] += PSQT::kacc[pc][to][i] - PSQT::kacc[pc][from][i];
#endif"""
            assert "  psq += PSQT::psq[pc][s];" in pt
            pt = pt.replace("  psq += PSQT::psq[pc][s];", add_code, 1)
            pt = pt.replace("  psq -= PSQT::psq[pc][s];", sub_code, 1)
            pt = pt.replace("  psq += PSQT::psq[pc][to] - PSQT::psq[pc][from];", mov_code, 1)
            pos_h.write_text(pt)

    # 2. Patch pawns.h & pawns.cpp (88-byte compact Entry + 4x faster OwnPairSlot/OppPairSlot!)
    has_kextra = has_sh2d or has_kbox
    if has_ppairs or has_kextra or has_exist:
        if has_kextra:
            ph_p = dst / "src" / "pawns.h"
            pt = ph_p.read_text()
            pt = pt.replace(
                "  Score pawn_score(Color c) const { return scores[c]; }",
                "  Score pawn_score(Color c) const { return scores[c]; }\n  Score king_extra(Color c) const { return kingExtra[c]; }",
                1,
            )
            pt = pt.replace(
                "    return  kingSquares[Us] == pos.square<KING>(Us) && castlingRights[Us] == pos.castling_rights(Us)",
                "    return  kingSquares[Us] == uint8_t(pos.square<KING>(Us)) && castlingRights[Us] == uint8_t(pos.castling_rights(Us))",
                1,
            )
            pt = pt.replace(
                "  Square kingSquares[COLOR_NB];\n  Score kingSafety[COLOR_NB];\n  int castlingRights[COLOR_NB];",
                "  Score kingSafety[COLOR_NB];\n  Score kingExtra[COLOR_NB];\n  uint8_t kingSquares[COLOR_NB];\n  uint8_t castlingRights[COLOR_NB];",
                1,
            )
            ph_p.write_text(pt)

        pc_p = dst / "src" / "pawns.cpp"
        pt = pc_p.read_text()
        pt = pt.replace('#include "thread.h"', '#include "thread.h"\n#include "sf19_tables.h"', 1)

        if has_kextra:
            pt = pt.replace("    e->kingSquares[Us] = SQ_NONE;", "    e->kingSquares[Us] = uint8_t(SQ_NONE);", 1)
            pt = pt.replace("  kingSquares[Us] = ksq;\n  castlingRights[Us] = pos.castling_rights(Us);",
                            "  kingSquares[Us] = uint8_t(ksq);\n  castlingRights[Us] = uint8_t(pos.castling_rights(Us));", 1)

        if has_exist:
            emg, eeg = fams[15]
            def upd_sc(name, orig_mg, orig_eg, idx):
                return f"constexpr Score {name} = S({orig_mg + int(emg[idx])}, {orig_eg + int(eeg[idx])});"
            reps = [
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
            ]
            for old_s, new_s in reps:
                assert old_s in pt, f"missing in pawns.cpp: {old_s}"
                pt = pt.replace(old_s, new_s, 1)
            old_conn = "            score += make_score(v, v * (r - 2) / 4);"
            new_conn = """            score += make_score(v, v * (r - 2) / 4);
            if (r >= 1 && r <= 6) score += SF19Tables::ExistDelta[194 + r - 1] * (2 + bool(phalanx) - bool(opposed));
            score += SF19Tables::ExistDelta[200] * popcount(support);"""
            assert old_conn in pt
            pt = pt.replace(old_conn, new_conn, 1)

        if has_ppairs:
            pp_code = """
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
            old_pe = "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n\n  return e;"
            assert old_pe in pt
            pt = pt.replace(old_pe, "  e->scores[WHITE] = evaluate<WHITE>(pos, e);\n  e->scores[BLACK] = evaluate<BLACK>(pos, e);\n" + pp_code + "\n  return e;", 1)

        if has_kextra:
            old_dks_top = "  Score shelter = evaluate_shelter<Us>(pos, ksq);"
            pt = pt.replace(old_dks_top, "  kingExtra[Us] = SCORE_ZERO;\n  Score shelter = evaluate_shelter<Us>(pos, ksq);", 1)
            if has_sh2d:
                old_sh = "      int d = edge_distance(f);\n      bonus += make_score(ShelterStrength[d][ourRank], 0);"
                new_sh = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);
      if (ksq == pos.square<KING>(Us)) {
          int rel_idx = (file_of(ksq) >= FILE_E) ? (int(center) + 1 - int(f)) : (int(f) - (int(center) - 1));
          const_cast<Entry*>(this)->kingExtra[Us] += SF19Tables::Shelter2DTable[rel_idx * 49 + std::min(ourRank, 6) * 7 + std::min(theirRank, 6)];
      }"""
                assert old_sh in pt
                pt = pt.replace(old_sh, new_sh, 1)
            if has_kbox:
                kb_p = """
  {
      Bitboard mask = SF19Tables::KBoxMask[Us][ksq];
      Bitboard op = pos.pieces(Us, PAWN) & mask, tp = pos.pieces(~Us, PAWN) & mask;
      if (op | tp) {
          const uint8_t* cmap = SF19Tables::KBoxCell[Us][ksq];
          Score ke = SCORE_ZERO;
          const Score* ownTbl = SF19Tables::KboxByPc[Us][make_piece(Us, PAWN)];
          const Score* oppTbl = SF19Tables::KboxByPc[Us][make_piece(~Us, PAWN)];
          while (op) ke += ownTbl[cmap[pop_lsb(op)]];
          while (tp) ke += oppTbl[cmap[pop_lsb(tp)]];
          kingExtra[Us] += ke;
      }
  }
"""
                pt = pt.replace("  return shelter - make_score(0, 16 * minPawnDist);", kb_p + "  return shelter - make_score(0, 16 * minPawnDist);", 1)
        pc_p.write_text(pt)

    # 3. Patch evaluate.cpp
    ev_p = dst / "src" / "evaluate.cpp"
    et = ev_p.read_text()
    et = et.replace('#include "pawns.h"', '#include "pawns.h"\n#include "sf19_tables.h"', 1)

    if has_exist:
        emg, eeg = fams[15]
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
            for pt in range(4):
                elems = []
                for m_i, (om, oe) in enumerate(orig_mob[pt]):
                    idx = q * 66 + moff[pt] + m_i
                    elems.append(f"S({om + int(emg[idx]):4d},{oe + int(eeg[idx]):4d})")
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
            ("constexpr Score KingProtector[] = { S(9, 9), S(7, 9) };",
             f"constexpr Score KingProtector[] = {{ {sc_str(9,9,137)}, {sc_str(7,9,138)} }};"),
            ("constexpr Score Outpost[] = { S(54, 34), S(31, 25) };",
             f"constexpr Score Outpost[] = {{ {sc_str(54,34,132)}, {sc_str(31,25,133)} }};"),
            ("constexpr Score PassedRank[RANK_NB] = {\n    S(0, 0), S(2, 38), S(15, 36), S(22, 50), S(64, 81), S(166, 184), S(284, 269)\n  };",
             f"constexpr Score PassedRank[RANK_NB] = {{\n    S(0, 0), {sc_str(2,38,152)}, {sc_str(15,36,153)}, {sc_str(22,50,154)}, {sc_str(64,81,155)}, {sc_str(166,184,156)}, {sc_str(284,269,157)}\n  }};"),
            ("constexpr Score RookOnClosedFile = S(10, 5);", f"constexpr Score RookOnClosedFile = {sc_str(10,5,147)};"),
            ("constexpr Score RookOnOpenFile[] = { S(18, 8), S(49, 26) };", f"constexpr Score RookOnOpenFile[] = {{ {sc_str(18,8,145)}, {sc_str(49,26,146)} }};"),
            ("constexpr Score ThreatByMinor[PIECE_TYPE_NB] = {\n    S(0, 0), S(6, 37), S(64, 50), S(82, 57), S(103, 130), S(81, 163)\n  };",
             f"constexpr Score ThreatByMinor[PIECE_TYPE_NB] = {{\n    S(0, 0), {sc_str(6,37,164)}, {sc_str(64,50,165)}, {sc_str(82,57,166)}, {sc_str(103,130,167)}, {sc_str(81,163,168)}\n  }};"),
            ("constexpr Score ThreatByRook[PIECE_TYPE_NB] = {\n    S(0, 0), S(3, 44), S(36, 71), S(44, 59), S(0, 39), S(60, 39)\n  };",
             f"constexpr Score ThreatByRook[PIECE_TYPE_NB] = {{\n    S(0, 0), {sc_str(3,44,169)}, {sc_str(36,71,170)}, {sc_str(44,59,171)}, {sc_str(0,39,172)}, {sc_str(60,39,173)}\n  }};"),
            ("constexpr Score UncontestedOutpost  = S(  0, 10);", f"constexpr Score UncontestedOutpost  = {sc_str(0,10,135)};"),
            ("constexpr Score BishopOnKingRing    = S( 24,  0);", f"constexpr Score BishopOnKingRing    = {sc_str(24,0,151)};"),
            ("constexpr Score BishopXRayPawns     = S(  4,  5);", f"constexpr Score BishopXRayPawns     = {sc_str(4,5,143)};"),
            ("constexpr Score Hanging             = S( 72, 40);", f"constexpr Score Hanging             = {sc_str(72,40,175)};"),
            ("constexpr Score KnightOnQueen       = S( 16, 11);", f"constexpr Score KnightOnQueen       = {sc_str(16,11,180)};"),
            ("constexpr Score LongDiagonalBishop  = S( 45,  0);", f"constexpr Score LongDiagonalBishop  = {sc_str(45,0,144)};"),
            ("constexpr Score MinorBehindPawn     = S( 18,  3);", f"constexpr Score MinorBehindPawn     = {sc_str(18,3,136)};"),
            ("constexpr Score PassedFile          = S( 13,  8);", f"constexpr Score PassedFile          = {sc_str(13,8,158)};"),
            ("constexpr Score ReachableOutpost    = S( 33, 19);", f"constexpr Score ReachableOutpost    = {sc_str(33,19,134)};"),
            ("constexpr Score RestrictedPiece     = S(  6,  7);", f"constexpr Score RestrictedPiece     = {sc_str(6,7,177)};"),
            ("constexpr Score RookOnKingRing      = S( 16,  0);", f"constexpr Score RookOnKingRing      = {sc_str(16,0,150)};"),
            ("constexpr Score SliderOnQueen       = S( 62, 21);", f"constexpr Score SliderOnQueen       = {sc_str(62,21,181)};"),
            ("constexpr Score ThreatByKing        = S( 24, 87);", f"constexpr Score ThreatByKing        = {sc_str(24,87,174)};"),
            ("constexpr Score ThreatByPawnPush    = S( 48, 39);", f"constexpr Score ThreatByPawnPush    = {sc_str(48,39,179)};"),
            ("constexpr Score ThreatBySafePawn    = S(167, 99);", f"constexpr Score ThreatBySafePawn    = {sc_str(167,99,178)};"),
            ("constexpr Score TrappedRook         = S( 55, 13);", f"constexpr Score TrappedRook         = {sc_str(55,13,148)};"),
            ("constexpr Score WeakQueenProtection = S( 14,  0);", f"constexpr Score WeakQueenProtection = {sc_str(14,0,176)};"),
            ("constexpr Score WeakQueen           = S( 57, 19);", f"constexpr Score WeakQueen           = {sc_str(57,19,149)};"),
        ]
        for old_s, new_s in const_reps:
            assert old_s in et, f"missing in evaluate.cpp: {old_s}"
            et = et.replace(old_s, new_s, 1)
        old_pk = """            // If blockSq is not the queening square then consider also a second push
            if (r != RANK_7)
                bonus -= make_score(0, king_proximity(Us, blockSq + Up) * w);"""
        new_pk = old_pk + """
            bonus += SF19Tables::ExistDelta[159] * ((king_proximity(Them, blockSq) * 19 / 4) * w / 16)
                   - SF19Tables::ExistDelta[160] * ((king_proximity(Us, blockSq) * 2 + (r != RANK_7 ? king_proximity(Us, blockSq + Up) : 0)) * w / 16);"""
        assert old_pk in et
        et = et.replace(old_pk, new_pk, 1)
        old_pf = "                bonus += make_score(k * w, k * w);"
        new_pf = "                bonus += make_score(k * w, k * w) + SF19Tables::ExistDelta[161] * (k * w / 32);"
        assert old_pf in et
        et = et.replace(old_pf, new_pf, 1)

    # Exact kd>100 gated F22 KD_CAL_14 inside Evaluation::king() (0 extra bitboards!)
    if has_kdcal:
        old_kd = """    // Transform the kingDanger units into a Score, and subtract it from the evaluation
    if (kingDanger > 100)
        score -= make_score(kingDanger * kingDanger / 4096, kingDanger / 16);"""
        new_kd = """    // Transform the kingDanger units into a Score, and subtract it from the evaluation
    if (kingDanger > 100) {
        score -= make_score(kingDanger * kingDanger / 4096, kingDanger / 16);
        int scR = bool(rookChecks), scQ = bool(queenChecks), scB = bool(bishopChecks), scN = bool(knightChecks & safe);
        score -= SF19Tables::KDCalTable[0]  * ((kingAttackersCount[Them] * kingAttackersWeight[Them]) / 32)
               + SF19Tables::KDCalTable[1]  * popcount(kingRing[Us] & weak)
               + SF19Tables::KDCalTable[2]  * popcount(unsafeChecks)
               + SF19Tables::KDCalTable[3]  * popcount(pos.blockers_for_king(Us))
               + SF19Tables::KDCalTable[4]  * kingAttacksCount[Them]
               + SF19Tables::KDCalTable[5]  * kingFlankAttack
               - SF19Tables::KDCalTable[6]  * kingFlankDefense
               + SF19Tables::KDCalTable[7]  * (scR + scQ + scB + scN)
               + SF19Tables::KDCalTable[8]  * scR
               + SF19Tables::KDCalTable[9]  * scQ
               + SF19Tables::KDCalTable[10] * scB
               + SF19Tables::KDCalTable[11] * scN
               + SF19Tables::KDCalTable[12] * (kingDanger / 64)
               + SF19Tables::KDCalTable[13] * (std::min(kingDanger * kingDanger / 4096, 2000) / 16);
    }"""
        assert old_kd in et
        et = et.replace(old_kd, new_kd, 1)

    # Read SIMD kacc[KACC_N] right at score initialization (O(1))
    pre_lazy = []
    if kpsq_zones > 0:
        if has_qsplit:
            pre_lazy.append("""    {
        int wk = int(pos.square<KING>(WHITE));
        int wf = (wk & 7) >= 4 ? 1 : 0;
        int wz = SF19Tables::king_zone_3(wk ^ (wf * 7)) * 2 + (pos.count<QUEEN>(BLACK) > 0 ? 1 : 0);
        int bk = int(flip_rank(pos.square<KING>(BLACK)));
        int bf = (bk & 7) >= 4 ? 1 : 0;
        int bz = SF19Tables::king_zone_3(bk ^ (bf * 7)) * 2 + (pos.count<QUEEN>(WHITE) > 0 ? 1 : 0);
        score += Score(pos.kacc_at(wz * 2 + wf)) - Score(pos.kacc_at(12 + bz * 2 + bf));
    }
""")
        else:
            pre_lazy.append(f"""    {{
        int wk = int(pos.square<KING>(WHITE));
        int wf = (wk & 7) >= 4 ? 1 : 0;
        int wz = SF19Tables::king_zone(wk ^ (wf * 7));
        int bk = int(flip_rank(pos.square<KING>(BLACK)));
        int bf = (bk & 7) >= 4 ? 1 : 0;
        int bz = SF19Tables::king_zone(bk ^ (bf * 7));
        score += Score(pos.kacc_at(wz * 2 + wf)) - Score(pos.kacc_at({2 * kpsq_zones} + bz * 2 + bf));
    }}
""")
    if has_qless:
        pre_lazy.append("    if (!pos.count<QUEEN>()) score += Score(pos.kacc_at(SF19Tables::QLESS_SLOT));\n")
    if has_open:
        pre_lazy.append("""    {
        int openNum = std::clamp(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>() - 16, 0, 8);
        if (openNum) {
            Score os = Score(pos.kacc_at(SF19Tables::OPEN_SLOT));
            score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
        }
    }
""")
    if has_phase4:
        pre_lazy.append("""    {
        int pb = std::min((int(pos.count<ALL_PIECES>()) - 1) / 8, 3);
        score += Score(pos.kacc_at(SF19Tables::PHASE4_SLOT + pb));
    }
""")
    if pre_lazy:
        old_init_s = "    Score score = pos.psq_score() + me->imbalance();"
        assert old_init_s in et
        et = et.replace(old_init_s, old_init_s + "\n" + "".join(pre_lazy), 1)

    # Post-king additions: kingExtra, 3x faster KBOX_5x5, KK_CASTLE, KING_SQ_Q, Sparse COORD_MATRIX, STRAT_12
    post_king = []
    if has_kextra:
        post_king.append("    score += pe->king_extra(WHITE) - pe->king_extra(BLACK);\n")
    if has_kbox:
        post_king.append("""    {
        auto box_pcs = [&](Color us) -> Score {
            Square ksq = pos.square<KING>(us);
            Bitboard near = (pos.pieces() ^ pos.pieces(PAWN, KING)) & SF19Tables::KBoxMask[us][ksq];
            if (!near) return SCORE_ZERO;
            const uint8_t* cmap = SF19Tables::KBoxCell[us][ksq];
            const Score (*pcTbl)[25] = SF19Tables::KboxByPc[us];
            Score sc = SCORE_ZERO;
            while (near) {
                Square sq = pop_lsb(near);
                sc += pcTbl[pos.piece_on(sq)][cmap[sq]];
            }
            return sc;
        };
        score += box_pcs(WHITE) - box_pcs(BLACK);
    }
""")
    if has_kk:
        post_king.append("""    {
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
""")
    if has_kingq:
        post_king.append("""    {
        int units = std::min(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>(), 24);
        int qcnt = pos.count<QUEEN>();
        int qbk = (qcnt >= 2) ? 0 : (qcnt == 1 ? 1 : (units >= 6 ? 2 : 3));
        int wk = int(pos.square<KING>(WHITE)), bk = int(flip_rank(pos.square<KING>(BLACK)));
        int wf = wk & 7, bf = bk & 7;
        score += SF19Tables::KingSqQTable[qbk * 32 + (wk >> 3) * 4 + (wf < 4 ? wf : 7 - wf)]
               - SF19Tables::KingSqQTable[qbk * 32 + (bk >> 3) * 4 + (bf < 4 ? bf : 7 - bf)];
    }
""")
    coord_active = 0
    if has_coord:
        c_code, coord_active = build_sparse_coord_code(*fams[18], thresh=coord_thresh)
        post_king.append(c_code)
    if has_strat:
        post_king.append("""    {
        bool oppCastled = ((file_of(pos.square<KING>(WHITE)) >= FILE_E) != (file_of(pos.square<KING>(BLACK)) >= FILE_E));
        auto strat_side = [&](Color us) -> Score {
            Color them = ~us;
            Score sc = SCORE_ZERO;
            Bitboard sm = mobilityArea[us] & ~attackedBy[them][ALL_PIECES];
            sc += SF19Tables::StratTable[0] * popcount(attackedBy[us][KNIGHT] & sm)
                + SF19Tables::StratTable[1] * popcount(attackedBy[us][BISHOP] & sm)
                + SF19Tables::StratTable[2] * popcount(attackedBy[us][ROOK]   & sm)
                + SF19Tables::StratTable[3] * popcount(attackedBy[us][QUEEN]  & sm);
            if (oppCastled && pos.count<QUEEN>(us))
                sc += SF19Tables::StratTable[4] * kingAttackersCount[us];
            Bitboard myPass = pe->passed_pawns(us);
            while (myPass) {
                Square ps = pop_lsb(myPass);
                Bitboard behind = forward_file_bb(them, ps);
                if (behind & pos.pieces(us, ROOK))   sc += SF19Tables::StratTable[5];
                if (behind & pos.pieces(them, ROOK)) sc -= SF19Tables::StratTable[6];
                if (attackedBy[us][PAWN] & ps)       sc += SF19Tables::StratTable[7];
            }
            Bitboard epDown = (us == WHITE) ? shift<SOUTH>(pos.pieces(BLACK, PAWN)) : shift<NORTH>(pos.pieces(WHITE, PAWN));
            if (Bitboard nb = pos.pieces(us, KNIGHT) & epDown)
                sc += SF19Tables::StratTable[8] * popcount(nb);
            if (pos.count<ROOK>(us) >= 2 && (attackedBy[us][ROOK] & pos.pieces(us, ROOK)))
                sc += SF19Tables::StratTable[9];
            if (attackedBy[us][BISHOP] & pos.pieces(us, QUEEN)) sc += SF19Tables::StratTable[10];
            if (attackedBy[us][ROOK]   & pos.pieces(us, QUEEN)) sc += SF19Tables::StratTable[11];
            return sc;
        };
        score += strat_side(WHITE) - strat_side(BLACK);
    }
""")
    if post_king:
        old_ak = "    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();"
        assert old_ak in et
        et = et.replace(old_ak, old_ak + "\n" + "".join(post_king), 1)

    ev_p.write_text(et)
    meta["mask"] = f"0x{mask:06x}"
    meta["scale"] = scale
    meta["weight_file"] = str(weight_path.name)
    meta["coord_active"] = coord_active
    return meta


CANDIDATES = [
    ("w3_fast1cl_sq",    "fast1cl_sq.bin",    0.70, 4),
    ("w3_fast1cl_q",     "fast1cl_q.bin",     0.65, 4),
    ("w3_fast1cl_act",   "fast1cl_act.bin",   0.65, 4),
    ("w3_core_dag3",     "core_dag3.bin",     0.75, 4),
    ("w3_1cl_coord_sq",  "1cl_coord_sq.bin",  0.70, 5),
    ("w3_1cl_coord_kd",  "1cl_coord_kd.bin",  0.70, 5),
    ("w3_full_sq75",     "full_sq.bin",       0.75, 5),
    ("w3_full_act65",    "full_act.bin",      0.65, 5),
    ("w3_qsplit_sq75",   "qsplit_sq.bin",     0.75, 5),
    ("w3_4phase_sq75",   "4phase_sq.bin",     0.75, 5),
]


def main() -> None:
    wdir = HERE / "analysis" / "w3_weights"
    manifest = {}
    names = []
    for name, wfile, sc, cthr in CANDIDATES:
        meta = patch_tree(HERE / "trees" / name, name, wdir / wfile, sc, coord_thresh=cthr)
        manifest[name] = meta
        names.append(name)
        print(f"Built W3 tree trees/{name:17s} mask={meta['mask']} scale={sc:.2f} kacc={meta['kacc_n']:2d} coord_act={meta['coord_active']:2d} total={meta['total_scores']:4d} new={meta['new_scores']:4d}")
    (HERE / "engines.json").write_text(json.dumps(names, indent=2) + "\n")
    (HERE / "analysis" / "w3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
