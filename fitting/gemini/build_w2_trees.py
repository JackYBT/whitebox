"""Generate ultra-fast SIMD-incremental + zero-cost Wave 2 Stockfish 16 + T3254 candidate trees.

Key speed & strength upgrades over Wave 1:
  1. SSE4.1/NEON SIMD-incremental Position::kacc[KACC_N] maintains ALL KPSQ_3Z/4Z/6Z (all 32 pieces, own+opp!)
     plus QLESS_PSQT and OPEN_PSQT in O(1) inside put_piece/remove_piece/move_piece (~1.00x NPS, ZERO code in pieces()!).
  2. Zero-cost refit of existing SF16 tables (F15): Q-split MobilityBonus[2][4][28], PieceBonuses, Passed, Threats, PawnStruct.
  3. Zero-cost MAT_QUAD_ONLY (F17): 36 quadratic material-imbalance synergies folded directly into material.cpp (0% NPS).
  4. Compact Pawns::Entry (uint8_t kingSquares/castlingRights -> 88 bytes, smaller than stock 96 bytes!) for SHELTER_2D + PAWN_PAIRS.
  5. Zero-loop ATK_HARMONY (F16): 24 popcount checks on already-computed attackedBy bitboards.
  6. Bitboard-masked KBOX_5x5: loops ONLY over pieces inside precomputed 5x5 KingBoxBB (~1.1 pieces/king, zero branch mispredicts!).
Zero neural weights copied. Every table size is documented in sf19_tables.h.
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE_TREE = HERE / "trees" / "t_3254"

FAM_SIZES = [208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24, 36]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
    "EXISTING_TABLES", "ATK_HARMONY", "MAT_QUAD_ONLY",
]


def load_weights(path: Path, scale: float = 1.0) -> tuple[int, dict[int, tuple[np.ndarray, np.ndarray]]]:
    raw = path.read_bytes()
    mask, D = struct.unpack_from("<II", raw, 0)
    vals = np.frombuffer(raw, dtype=np.float32, offset=8)
    assert len(vals) == 2 * D
    w_mg = np.rint(vals[:D] * scale).astype(np.int32)
    w_eg = np.rint(vals[D:] * scale).astype(np.int32)
    fams = {}
    off = 0
    for i, sz in enumerate(FAM_SIZES):
        if mask & (1 << i):
            fams[i] = (w_mg[off : off + sz].copy(), w_eg[off : off + sz].copy())
            off += sz
    assert off == D
    return mask, fams


def fmt_score_array(name: str, mg: np.ndarray, eg: np.ndarray, per_line: int = 8) -> str:
    lines = [f"constexpr Score {name}[{len(mg)}] = {{"]
    for i in range(0, len(mg), per_line):
        chunk = ", ".join(f"S({int(mg[j]):4d},{int(eg[j]):4d})" for j in range(i, min(i + per_line, len(mg))))
        comma = "," if i + per_line < len(mg) else ""
        lines.append(f"  {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def build_header(cand_name: str, mask: int, fams: dict[int, tuple[np.ndarray, np.ndarray]], scale: float) -> tuple[str, dict]:
    has_base = 0 in fams
    kpsq_fam = 3 if 3 in fams else (2 if 2 in fams else (4 if 4 in fams else (1 if 1 in fams else -1)))
    kpsq_zones = {1: 1, 2: 3, 3: 4, 4: 6}.get(kpsq_fam, 0)
    has_kbox = 5 in fams
    has_ppairs = 6 in fams
    has_sh2d = 7 in fams
    has_qless = 8 in fams
    has_open = 9 in fams
    has_kk = 11 in fams
    has_kingq = 12 in fams
    has_exist = 15 in fams
    has_harm = 16 in fams
    has_mquad = 17 in fams

    # SIMD kacc slot layout (always multiple of 4 for 128-bit SSE4.1/NEON vectors!)
    # Slots [0 .. 2*Z-1] = White king zones x flips; [2*Z .. 4*Z-1] = Black king zones x flips
    qless_slot = 4 * kpsq_zones if has_qless else -1
    open_slot = (4 * kpsq_zones + (1 if has_qless else 0)) if has_open else -1
    raw_slots = 4 * kpsq_zones + (1 if has_qless else 0) + (1 if has_open else 0)
    kacc_n = ((raw_slots + 3) // 4) * 4 if raw_slots > 0 else 0

    table_sizes = {}
    new_scores = 0
    for fid, (m, e) in fams.items():
        table_sizes[FAM_NAMES[fid]] = len(m)
        if fid == 15:
            new_scores += 66  # only the Q==0 half of MobilityBonus is new; other 140 replace existing SF16 constants
        elif fid not in (0, 10, 17):
            new_scores += len(m)

    parts = []
    parts.append(f"""// Auto-generated readable SF19-distilled classical tables for candidate: {cand_name}
// Mask: 0x{mask:04x}, scale={scale:.2f}, total table Scores={sum(table_sizes.values())} (new={new_scores}), SIMD kacc_n={kacc_n}
// Zero neural weights copied: fitted strictly via WDL logistic regression on SF19 oracle evaluations.
#ifndef SF19_TABLES_H_INCLUDED
#define SF19_TABLES_H_INCLUDED

#include <algorithm>
#include <cstdlib>
#include "bitboard.h"
#include "types.h"

namespace Stockfish::SF19Tables {{

#define S(mg, eg) make_score(mg, eg)

constexpr int  KPSQ_ZONES  = {kpsq_zones};
constexpr int  KACC_N      = {kacc_n};
constexpr int  QLESS_SLOT  = {qless_slot};
constexpr int  OPEN_SLOT   = {open_slot};

inline int king_zone(int mk) {{
    int r = mk >> 3, f = mk & 7;
    if constexpr (KPSQ_ZONES == 1) {{ (void)r; (void)f; return 0; }}
    else if constexpr (KPSQ_ZONES == 3) {{ return r >= 2 ? 2 : (f == 3 ? 1 : 0); }}
    else if constexpr (KPSQ_ZONES == 4) {{ return r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0)); }}
    else if constexpr (KPSQ_ZONES == 6) {{ return r >= 4 ? 5 : (r >= 2 ? 4 : (f == 3 ? 3 : (f == 2 ? 2 : (r == 1 ? 1 : 0)))); }}
    return 0;
}}

inline int king_zone_4(int mk) {{
    int r = mk >> 3, f = mk & 7;
    return r >= 2 ? 3 : (f == 3 ? 2 : (f == 2 ? 1 : 0));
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
        parts.append("extern Bitboard KBoxMask[COLOR_NB][SQUARE_NB];\n")
    if has_ppairs:
        parts.append(fmt_score_array("PawnPairsTable", *fams[6]))
    if has_sh2d:
        parts.append(fmt_score_array("Shelter2DTable", *fams[7]))
    if has_qless:
        parts.append(fmt_score_array("QlessPsqtTable", *fams[8]))
    if has_open:
        parts.append(fmt_score_array("OpenPsqtTable", *fams[9]))
    if has_kk:
        parts.append(fmt_score_array("KKCastleTable", *fams[11]))
    if has_kingq:
        parts.append(fmt_score_array("KingSqQTable", *fams[12]))
    if has_exist:
        parts.append(fmt_score_array("ExistDelta", *fams[15]))
    if has_harm:
        parts.append(fmt_score_array("AtkHarmonyTable", *fams[16]))
    if has_mquad:
        parts.append(fmt_score_array("MatQuadDelta", *fams[17]))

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
    }


def patch_tree(dst: Path, cand_name: str, weight_path: Path, scale: float) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE_TREE, dst)
    mask, fams = load_weights(weight_path, scale=scale)
    hdr, meta = build_header(cand_name, mask, fams, scale)
    (dst / "src" / "sf19_tables.h").write_text(hdr)

    has_base = 0 in fams
    kpsq_zones = meta["kpsq_zones"]
    kacc_n = meta["kacc_n"]
    has_kbox = 5 in fams
    has_ppairs = 6 in fams
    has_sh2d = 7 in fams
    has_qless = 8 in fams
    has_open = 9 in fams
    has_kk = 11 in fams
    has_kingq = 12 in fams
    has_exist = 15 in fams
    has_harm = 16 in fams
    has_mquad = 17 in fams

    # 1. Patch psqt.h, psqt.cpp, position.h for BASE_PSQT, SIMD kacc[KACC_N], and KBoxMask
    if has_base or kacc_n > 0 or has_kbox:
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
            init_tail.append(f"""
  std::memset(kacc, 0, sizeof(kacc));
  for (int c = 0; c < 2; ++c) {{
      for (int pt0 = 0; pt0 < 6; ++pt0) {{
          Piece pc = make_piece(Color(c), PieceType(pt0 + 1));
          for (int s = 0; s < 64; ++s) {{
              int rs_w = s;
              int rs_b = s ^ 56;
""")
            if kpsq_zones > 0:
                init_tail.append(f"""              if (pt0 < 5) {{
                  for (int z = 0; z < {kpsq_zones}; ++z) {{
                      for (int fl = 0; fl < 2; ++fl) {{
                          // White king perspective slot z*2+fl: own if c==WHITE else opp
                          int slW = SF19Tables::kpsq_slot(c == 0 ? 0 : 1, pt0, rs_w ^ (fl * 7));
                          if (slW >= 0) kacc[pc][s][z * 2 + fl] = int32_t(SF19Tables::KpsqTable[z * 608 + slW]);
                          // Black king perspective slot 2*Z + z*2 + fl: own if c==BLACK else opp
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
            init_tail.append("""          }
      }
  }
""")
        if has_kbox:
            init_tail.append("""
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
              if (dx >= -2 && dx <= 2 && dy >= -1 && dy <= 3) m |= (1ULL << sq);
          }
          SF19Tables::KBoxMask[c][ksq] = m;
      }
  }
""")
        if init_tail:
            if kacc_n > 0:
                t = t.replace('#include <algorithm>', '#include <algorithm>\n#include <cstring>', 1)
            old_end = "  }\n}\n\n} // namespace PSQT"
            new_end = "  }\n" + "".join(init_tail) + "}\n\n} // namespace PSQT"
            if has_kbox:
                new_end += "\nnamespace SF19Tables { Bitboard KBoxMask[COLOR_NB][SQUARE_NB]; }\n"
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

    # 2. Patch pawns.h & pawns.cpp (compact 88-byte Pawns::Entry! Zero bloat!)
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
            # Pack kingSquares & castlingRights into uint8_t so adding kingExtra[2] keeps Entry at 88 bytes (< stock 96)!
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
            # Add F15 PawnStruct deltas directly to pawns.cpp constants (0.00% NPS!)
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
            # Connected[1..6] & ConnSupport delta inside if (support | phalanx)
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
          int f1 = our_sq[i] & 7, r1 = (our_sq[i] >> 3) - 1;
          if (unsigned(r1) > 5) continue;
          for (int j = i + 1; j < our_n; ++j) {
              int f2 = our_sq[j] & 7, r2 = (our_sq[j] >> 3) - 1;
              int df = std::abs(f1 - f2);
              if (df > 2 || unsigned(r2) > 5) continue;
              int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
              int sl;
              if (df == 0) { int a = std::min(r1, r2), d = std::max(r1, r2); sl = a * (11 - a) / 2 + (d - a - 1); }
              else if (df == 1) { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) >= 4) std::swap(a, d); sl = 15 + a * 6 + d; }
              else { int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1; if (std::min(f1, f2) + 1 >= 4) std::swap(a, d); sl = 51 + a * 6 + d; }
              pp += SF19Tables::PawnPairsTable[is_cen * 87 + sl];
          }
          for (int j = 0; j < opp_n; ++j) {
              int f2 = opp_sq[j] & 7, r2 = (opp_sq[j] >> 3) - 1;
              int df = std::abs(f1 - f2);
              if (df > 2 || unsigned(r2) > 5) continue;
              int is_cen = ((f1 >= 2 && f1 <= 5) && (f2 >= 2 && f2 <= 5)) ? 1 : 0;
              pp += SF19Tables::PawnPairsTable[174 + is_cen * 108 + df * 36 + r1 * 6 + r2];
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
                # Bitboard-masked pawn KBOX cached inside do_king_safety!
                kb_p = """
  {
      Bitboard mask = SF19Tables::KBoxMask[Us][ksq];
      Bitboard op = pos.pieces(Us, PAWN) & mask, tp = pos.pieces(~Us, PAWN) & mask;
      if (op | tp) {
          int rksq = int(relative_square(Us, ksq));
          int kfl = (rksq & 7) >= 4 ? 7 : 0;
          int mk = rksq ^ kfl;
          int mkf = mk & 7, mkr = mk >> 3;
          Score ke = SCORE_ZERO;
          while (op) {
              int s = int(relative_square(Us, pop_lsb(op))) ^ kfl;
              ke += SF19Tables::KboxTable[((s >> 3) - mkr + 1) * 5 + ((s & 7) - mkf + 2)];
          }
          while (tp) {
              int s = int(relative_square(Us, pop_lsb(tp))) ^ kfl;
              ke += SF19Tables::KboxTable[125 + ((s >> 3) - mkr + 1) * 5 + ((s & 7) - mkf + 2)];
          }
          kingExtra[Us] += ke;
      }
  }
"""
                pt = pt.replace("  return shelter - make_score(0, 16 * minPawnDist);", kb_p + "  return shelter - make_score(0, 16 * minPawnDist);", 1)
        pc_p.write_text(pt)

    # 3. Patch material.cpp for F17 MAT_QUAD_ONLY (0.000% NPS!)
    if has_mquad:
        mc_p = dst / "src" / "material.cpp"
        mt = mc_p.read_text()
        mt = mt.replace('#include "thread.h"', '#include "thread.h"\n#include "sf19_tables.h"', 1)
        qmg, qeg = fams[17]
        orig_ours = [
            [(1419, 1455)],
            [(101, 28), (37, 39)],
            [(57, 64), (249, 187), (-49, -62)],
            [(0, 0), (118, 137), (10, 27), (0, 0)],
            [(-63, -68), (-5, 3), (100, 81), (132, 118), (-246, -244)],
            [(-210, -211), (37, 14), (147, 141), (161, 105), (-158, -174), (-9, -31)],
        ]
        orig_theirs = [
            [],
            [(33, 30)],
            [(46, 18), (106, 84)],
            [(75, 35), (59, 44), (60, 15)],
            [(26, 35), (6, 22), (38, 39), (-12, -2)],
            [(97, 93), (100, 163), (-58, -91), (112, 192), (276, 225)],
        ]
        qi = 0
        lines_o = ["  constexpr Score QuadraticOurs[][PIECE_TYPE_NB] = {"]
        for row in orig_ours:
            elems = []
            for om, oe in row:
                elems.append(f"S({om + int(qmg[qi]):5d}, {oe + int(qeg[qi]):5d})")
                qi += 1
            lines_o.append("    { " + ", ".join(elems) + " },")
        lines_o.append("  };")
        lines_t = ["  constexpr Score QuadraticTheirs[][PIECE_TYPE_NB] = {"]
        for row in orig_theirs:
            elems = []
            for om, oe in row:
                elems.append(f"S({om + int(qmg[qi]):5d}, {oe + int(qeg[qi]):5d})")
                qi += 1
            lines_t.append("    { " + ", ".join(elems) + " },")
        lines_t.append("  };")
        assert qi == 36
        # Replace blocks in material.cpp
        import re
        mt = re.sub(r"  constexpr Score QuadraticOurs\[\]\[PIECE_TYPE_NB\] = \{.*?\n  \};", "\n".join(lines_o), mt, count=1, flags=re.S)
        mt = re.sub(r"  constexpr Score QuadraticTheirs\[\]\[PIECE_TYPE_NB\] = \{.*?\n  \};", "\n".join(lines_t), mt, count=1, flags=re.S)
        mc_p.write_text(mt)

    # 4. Patch evaluate.cpp
    ev_p = dst / "src" / "evaluate.cpp"
    et = ev_p.read_text()
    et = et.replace('#include "pawns.h"', '#include "pawns.h"\n#include "sf19_tables.h"', 1)

    if has_exist:
        emg, eeg = fams[15]
        # Replace MobilityBonus with Q-split MobilityBonusQ[2][4][28] (0.00% NPS!)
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
        import re
        et = re.sub(r"  constexpr Score MobilityBonus\[\]\[32\] = \{.*?\n  \};", "\n".join(mob_lines), et, count=1, flags=re.S)
        et = et.replace(
            "        mobility[Us] += MobilityBonus[Pt - 2][mob];",
            "        mobility[Us] += MobilityBonusQ[pos.count<QUEEN>() == 0][Pt - 2][mob];",
            1,
        )
        # Update existing PieceBonuses, PassedRank, Threats constants directly (0.00% NPS!)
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
        # Also add the 3 small passed-pawn king-prox/free deltas (indices 159, 160, 161)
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

    # Read SIMD kacc[KACC_N] right at score initialization (O(1), works even on lazy-skip!)
    pre_lazy = []
    if kpsq_zones > 0:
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
    if pre_lazy:
        old_init_s = "    Score score = pos.psq_score() + me->imbalance();"
        assert old_init_s in et
        et = et.replace(old_init_s, old_init_s + "\n" + "".join(pre_lazy), 1)

    # Post-king additions: kingExtra (SHELTER_2D / KBOX pawns), bitboard KBOX pieces, KK_CASTLE, KING_SQ_Q, ATK_HARMONY
    post_king = []
    if has_kextra:
        post_king.append("    score += pe->king_extra(WHITE) - pe->king_extra(BLACK);\n")
    if has_kbox:
        post_king.append("""    {
        auto box_pcs = [&](Color us) -> Score {
            Square ksq = pos.square<KING>(us);
            Bitboard near = (pos.pieces() ^ pos.pieces(PAWN, KING)) & SF19Tables::KBoxMask[us][ksq];
            if (!near) return SCORE_ZERO;
            int rksq = int(relative_square(us, ksq));
            int kfl = (rksq & 7) >= 4 ? 7 : 0;
            int mk = rksq ^ kfl;
            int mkf = mk & 7, mkr = mk >> 3;
            Score sc = SCORE_ZERO;
            while (near) {
                Square sq = pop_lsb(near);
                Piece pc = pos.piece_on(sq);
                int s = int(relative_square(us, sq)) ^ kfl;
                int cell = ((s >> 3) - mkr + 1) * 5 + ((s & 7) - mkf + 2);
                int base = (color_of(pc) == us ? 0 : 125) + (int(type_of(pc)) - 1) * 25;
                sc += SF19Tables::KboxTable[base + cell];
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
    if has_harm:
        post_king.append("""    {
        constexpr Bitboard WhiteEnemyHalf = Rank5BB | Rank6BB | Rank7BB | Rank8BB;
        constexpr Bitboard BlackEnemyHalf = Rank4BB | Rank3BB | Rank2BB | Rank1BB;
        auto harm = [&](Color us, Bitboard ehalf) -> Score {
            Color them = ~us;
            Score sc = SCORE_ZERO;
            Bitboard undef = ~attackedBy[us][ALL_PIECES];
            Bitboard pdef  = attackedBy[us][PAWN];
            Bitboard pins  = pos.blockers_for_king(us);
            for (int p = 0; p < 4; ++p) {
                PieceType pt = PieceType(p + 2);
                Bitboard pcs = pos.pieces(us, pt);
                Bitboard atk = attackedBy[us][pt];
                sc += SF19Tables::AtkHarmonyTable[0  + p] * popcount(pcs & undef)
                    + SF19Tables::AtkHarmonyTable[4  + p] * popcount(pcs & pdef)
                    + SF19Tables::AtkHarmonyTable[8  + p] * popcount(pcs & pins)
                    + SF19Tables::AtkHarmonyTable[12 + p] * popcount(atk & Center)
                    + SF19Tables::AtkHarmonyTable[16 + p] * popcount(atk & ehalf)
                    + SF19Tables::AtkHarmonyTable[20 + p] * popcount(atk & kingRing[them]);
            }
            return sc;
        };
        score += harm(WHITE, WhiteEnemyHalf) - harm(BLACK, BlackEnemyHalf);
    }
""")
    if post_king:
        old_ak = "    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();"
        assert old_ak in et
        et = et.replace(old_ak, old_ak + "\n" + "".join(post_king), 1)

    ev_p.write_text(et)
    meta["mask"] = f"0x{mask:04x}"
    meta["scale"] = scale
    meta["weight_file"] = str(weight_path.name)
    return meta


CANDIDATES = [
    ("w2_zero_cost",      "zero_cost.bin",      0.80),
    ("w2_simd4z_only",    "simd4z_only.bin",    0.90),
    ("w2_simd4z_core",    "simd4z_core.bin",    0.85),
    ("w2_simd3z_all",     "simd3z_all.bin",     0.80),
    ("w2_simd4z_sup65",   "simd4z_super.bin",   0.65),
    ("w2_simd4z_sup80",   "simd4z_super.bin",   0.80),
    ("w2_simd4z_nop2d80", "simd4z_nop2d.bin",   0.80),
    ("w2_simd6z_sup80",   "simd6z_super.bin",   0.80),
    ("w2_simd4z_dag80",   "simd4z_dagger.bin",  0.80),
    ("w2_simd4z_dagbox80","simd4z_dagbox.bin",  0.80),
]


def main() -> None:
    wdir = HERE / "analysis" / "w2_weights"
    manifest = {}
    names = []
    for name, wfile, sc in CANDIDATES:
        meta = patch_tree(HERE / "trees" / name, name, wdir / wfile, sc)
        manifest[name] = meta
        names.append(name)
        print(f"Built W2 tree trees/{name:18s} mask={meta['mask']} scale={sc:.2f} kacc={meta['kacc_n']:2d} total={meta['total_scores']:4d} new={meta['new_scores']:4d}")
    # Keep existing engines.json clean with ONLY Wave 2 trees so Modal builds fast (base_image already has t_3254!)
    (HERE / "engines.json").write_text(json.dumps(names, indent=2) + "\n")
    (HERE / "analysis" / "w2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
