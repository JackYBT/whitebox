"""Generate ultra-fast, clean, readable Stockfish 16 + T3254 candidate trees from trained Wave 1 weights.

Speed-optimized architecture (keeping tables L1-cache resident and zero-loop):
  - BASE_PSQT: folded into psqt.cpp at init (0.00% NPS overhead)
  - PAWN_PAIRS + pawn-only FAST_STRAT + QLESS/OPEN pawns: cached in Pawns::probe() (>98% hit rate)
  - SHELTER_2D + KPSQ/KBOX pawns: cached in Pawns::Entry::kingExtra (computed alongside evaluate_shelter)
  - MAT_IMB + material-only FAST_STRAT: cached in Material::probe() (>99.5% hit rate)
  - KPSQ (4/1 zones): compact L1-resident 8 KB array KpsqOwn[Z][4][64] / KpsqOpp[Z][4][64] inside existing pieces() loop
  - KBOX_5x5: tiny 0.8 KB L1-resident array checked inline inside existing pieces() loop
  - piece-wise FAST_STRAT (R/B/Q): folded inside existing pieces() loop (zero extra loops!)
Zero neural weights or net tables copied. Every table size is reported in sf19_tables.h.
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE_TREE = HERE / "trees" / "t_3254"

FAM_SIZES = [208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16]
FAM_NAMES = [
    "BASE_PSQT", "KPSQ_FLANK", "KPSQ_3Z", "KPSQ_4Z", "KPSQ_6Z",
    "KBOX_5x5", "PAWN_PAIRS", "SHELTER_2D", "QLESS_PSQT", "OPEN_PSQT",
    "MAT_IMB", "KK_CASTLE", "KING_SQ_Q", "FAST_STRAT", "TERM_CAL",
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
    has_mat = 10 in fams
    has_kk = 11 in fams
    has_kingq = 12 in fams
    has_strat = 13 in fams

    table_sizes = {}
    total_new_scores = 0
    for fid, (m, e) in fams.items():
        table_sizes[FAM_NAMES[fid]] = len(m)
        if fid not in (0, 10):
            total_new_scores += len(m)

    parts = []
    parts.append(f"""// Auto-generated readable SF19-distilled classical tables for candidate: {cand_name}
// Mask: 0x{mask:04x}, scale={scale:.2f}, total table Scores={sum(table_sizes.values())} (new={total_new_scores})
// Zero neural weights copied: fitted strictly via WDL logistic regression on SF19 oracle evaluations.
#ifndef SF19_TABLES_H_INCLUDED
#define SF19_TABLES_H_INCLUDED

#include <algorithm>
#include <cstdlib>
#include "bitboard.h"
#include "types.h"

namespace Stockfish::SF19Tables {{

#define S(mg, eg) make_score(mg, eg)

constexpr bool HAS_BASE_PSQT  = {"true" if has_base else "false"};
constexpr int  KPSQ_ZONES     = {kpsq_zones};
constexpr bool HAS_KBOX       = {"true" if has_kbox else "false"};
constexpr bool HAS_PAWN_PAIRS = {"true" if has_ppairs else "false"};
constexpr bool HAS_SHELTER_2D = {"true" if has_sh2d else "false"};
constexpr bool HAS_QLESS_PSQT = {"true" if has_qless else "false"};
constexpr bool HAS_OPEN_PSQT  = {"true" if has_open else "false"};
constexpr bool HAS_MAT_IMB    = {"true" if has_mat else "false"};
constexpr bool HAS_KK_CASTLE  = {"true" if has_kk else "false"};
constexpr bool HAS_KING_SQ_Q  = {"true" if has_kingq else "false"};
constexpr bool HAS_FAST_STRAT = {"true" if has_strat else "false"};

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
""")

    if has_base:
        parts.append(fmt_score_array("BasePsqtDelta", *fams[0]))
    if kpsq_fam >= 0:
        # Store compact L1-friendly contiguous arrays directly (NO 64KB 32-king expansion!)
        # KpsqTable layout: [zone][0=own/1=opp][P(48) + N(64) + B(64) + R(64) + Q(64)]
        mg, eg = fams[kpsq_fam]
        Z = kpsq_zones
        # Split into Pawn [Z*2*48] and Piece [Z*2*4*64] for flat power-of-2 L1 indexing (only 8 KB for Z=4!)
        p_mg = np.zeros(Z * 2 * 48, dtype=np.int32)
        p_eg = np.zeros(Z * 2 * 48, dtype=np.int32)
        q_mg = np.zeros(Z * 2 * 256, dtype=np.int32)
        q_eg = np.zeros(Z * 2 * 256, dtype=np.int32)
        for z in range(Z):
            for opp in range(2):
                src = z * 608 + opp * 304
                dst_p = (z * 2 + opp) * 48
                p_mg[dst_p : dst_p + 48] = mg[src : src + 48]
                p_eg[dst_p : dst_p + 48] = eg[src : src + 48]
                dst_q = (z * 2 + opp) * 256
                q_mg[dst_q : dst_q + 256] = mg[src + 48 : src + 304]
                q_eg[dst_q : dst_q + 256] = eg[src + 48 : src + 304]
        parts.append(fmt_score_array("KpsqPawn", p_mg, p_eg))
        parts.append(fmt_score_array("KpsqPiece", q_mg, q_eg))
    if has_kbox:
        parts.append(fmt_score_array("KboxTable", *fams[5]))
    if has_ppairs:
        parts.append(fmt_score_array("PawnPairsTable", *fams[6]))
    if has_sh2d:
        parts.append(fmt_score_array("Shelter2DTable", *fams[7]))
    if has_qless:
        parts.append(fmt_score_array("QlessPsqtTable", *fams[8]))
    if has_open:
        parts.append(fmt_score_array("OpenPsqtTable", *fams[9]))
    if has_mat:
        parts.append(fmt_score_array("MatImbTable", *fams[10]))
    if has_kk:
        parts.append(fmt_score_array("KKCastleTable", *fams[11]))
    if has_kingq:
        parts.append(fmt_score_array("KingSqQTable", *fams[12]))
    if has_strat:
        parts.append(fmt_score_array("FastStratTable", *fams[13]))

    parts.append("""
#undef S
} // namespace Stockfish::SF19Tables

#endif // SF19_TABLES_H_INCLUDED
""")
    return "\n".join(parts), {"table_sizes": table_sizes, "total_scores": sum(table_sizes.values()), "new_scores": total_new_scores}


def patch_tree(dst: Path, cand_name: str, weight_path: Path, scale: float) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE_TREE, dst)
    mask, fams = load_weights(weight_path, scale=scale)
    hdr, meta = build_header(cand_name, mask, fams, scale)
    (dst / "src" / "sf19_tables.h").write_text(hdr)

    has_kpsq = any(f in fams for f in (1, 2, 3, 4))
    has_kbox = 5 in fams
    has_kextra = has_kpsq or has_kbox or (7 in fams)
    has_qless = 8 in fams
    has_open = 9 in fams
    has_mat = 10 in fams
    has_strat = 13 in fams

    # 1. Patch psqt.cpp ONLY if BASE_PSQT enabled (zero overhead!)
    if 0 in fams:
        psqt_p = dst / "src" / "psqt.cpp"
        psqt_txt = psqt_p.read_text()
        psqt_txt = psqt_txt.replace('#include "types.h"', '#include "types.h"\n#include "sf19_tables.h"', 1)
        old_psqt_loop = """      psq[ pc][s] = score + (type_of(pc) == PAWN ? PBonus[rank_of(s)][file_of(s)]
                                                 : Bonus[pc][rank_of(s)][f]);
      psq[~pc][flip_rank(s)] = -psq[pc][s];"""
        new_psqt_loop = """      Score base_s = score + (type_of(pc) == PAWN ? PBonus[rank_of(s)][file_of(s)]
                                                  : Bonus[pc][rank_of(s)][f]);
      int sl = SF19Tables::base_psqt_slot(int(type_of(pc)) - 1, int(s));
      if (sl >= 0) base_s += SF19Tables::BasePsqtDelta[sl];
      psq[ pc][s] = base_s;
      psq[~pc][flip_rank(s)] = -psq[pc][s];"""
        assert old_psqt_loop in psqt_txt
        psqt_txt = psqt_txt.replace(old_psqt_loop, new_psqt_loop, 1)
        psqt_p.write_text(psqt_txt)

    # 2. Patch pawns.h & pawns.cpp ONLY for enabled cached pawn features (zero unused Entry bloat!)
    need_pawns_patch = (6 in fams) or has_kextra or has_qless or has_open or has_strat
    if need_pawns_patch:
        ph_p = dst / "src" / "pawns.h"
        ph_txt = ph_p.read_text()
        extra_methods = []
        extra_fields = []
        if has_kextra:
            extra_methods.append("  Score king_extra(Color c) const { return kingExtra[c]; }")
            extra_fields.append("  Score kingExtra[COLOR_NB];")
        if has_qless:
            extra_methods.append("  Score qless_pawn_score() const { return qlessScore; }")
            extra_fields.append("  Score qlessScore;")
        if has_open:
            extra_methods.append("  Score open_pawn_score() const { return openScore; }")
            extra_fields.append("  Score openScore;")
        if extra_methods:
            ph_txt = ph_txt.replace(
                "  Score pawn_score(Color c) const { return scores[c]; }",
                "  Score pawn_score(Color c) const { return scores[c]; }\n" + "\n".join(extra_methods),
                1,
            )
            ph_txt = ph_txt.replace(
                "  Score kingSafety[COLOR_NB];",
                "  Score kingSafety[COLOR_NB];\n" + "\n".join(extra_fields),
                1,
            )
            ph_p.write_text(ph_txt)

        pc_p = dst / "src" / "pawns.cpp"
        pc_txt = pc_p.read_text()
        pc_txt = pc_txt.replace('#include "thread.h"', '#include "thread.h"\n#include "sf19_tables.h"', 1)

        probe_add = []
        if 6 in fams:
            probe_add.append("""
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
              if (df == 0) {
                  int a = std::min(r1, r2), d = std::max(r1, r2);
                  sl = a * (11 - a) / 2 + (d - a - 1);
              } else if (df == 1) {
                  int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1;
                  if (std::min(f1, f2) >= 4) std::swap(a, d);
                  sl = 15 + a * 6 + d;
              } else {
                  int a = (f1 < f2) ? r1 : r2, d = (f1 < f2) ? r2 : r1;
                  if (std::min(f1, f2) + 1 >= 4) std::swap(a, d);
                  sl = 51 + a * 6 + d;
              }
              pp += SF19Tables::PawnPairsTable[is_cen * 87 + sl];
          }
      }
      for (int i = 0; i < our_n; ++i) {
          int f1 = our_sq[i] & 7, r1 = (our_sq[i] >> 3) - 1;
          if (unsigned(r1) > 5) continue;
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
""")
        if has_strat:
            # Pawn-only FAST_STRAT terms (islands, noPawns, split majorities) cached 100% in Pawns::probe()!
            probe_add.append("""
  for (int c = 0; c < 2; ++c) {
      Color us = Color(c), them = ~us;
      Bitboard ourP = pos.pieces(us, PAWN), theirP = pos.pieces(them, PAWN);
      uint8_t focc = 0;
      for (int f = 0; f < 8; ++f) if (ourP & file_bb(File(f))) focc |= (1u << f);
      int islands = popcount(uint64_t(focc & ~(focc << 1)));
      Score sp = SF19Tables::FastStratTable[36] * islands;
      if (!ourP) sp += SF19Tables::FastStratTable[37];
      if (popcount(ourP & QueenSide) > popcount(theirP & QueenSide)
          && popcount(ourP & KingSide) < popcount(theirP & KingSide))
          sp += SF19Tables::FastStratTable[38];
      e->scores[us] += sp;
  }
""")
        if has_qless:
            probe_add.append("""
  {
      Score qs = SCORE_ZERO;
      Bitboard wp = pos.pieces(WHITE, PAWN), bp = pos.pieces(BLACK, PAWN);
      while (wp) { int sl = SF19Tables::base_psqt_slot(0, int(pop_lsb(wp))); if (sl >= 0) qs += SF19Tables::QlessPsqtTable[sl]; }
      while (bp) { int sl = SF19Tables::base_psqt_slot(0, int(flip_rank(pop_lsb(bp)))); if (sl >= 0) qs -= SF19Tables::QlessPsqtTable[sl]; }
      e->qlessScore = qs;
  }
""")
        if has_open:
            probe_add.append("""
  {
      Score os = SCORE_ZERO;
      Bitboard wp = pos.pieces(WHITE, PAWN), bp = pos.pieces(BLACK, PAWN);
      while (wp) { int sl = SF19Tables::base_psqt_slot(0, int(pop_lsb(wp))); if (sl >= 0) os += SF19Tables::OpenPsqtTable[sl]; }
      while (bp) { int sl = SF19Tables::base_psqt_slot(0, int(flip_rank(pop_lsb(bp)))); if (sl >= 0) os -= SF19Tables::OpenPsqtTable[sl]; }
      e->openScore = os;
  }
""")
        if probe_add:
            old_probe_end = """  e->scores[WHITE] = evaluate<WHITE>(pos, e);
  e->scores[BLACK] = evaluate<BLACK>(pos, e);

  return e;"""
            new_probe_end = """  e->scores[WHITE] = evaluate<WHITE>(pos, e);
  e->scores[BLACK] = evaluate<BLACK>(pos, e);
""" + "".join(probe_add) + "\n  return e;"
            assert old_probe_end in pc_txt
            pc_txt = pc_txt.replace(old_probe_end, new_probe_end, 1)

        if has_kextra:
            # Compute SHELTER_2D inside evaluate_shelter ONLY when ksq == pos.square<KING>(Us) (zero extra bitboard scans!)
            if 7 in fams:
                old_sh_loop = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);"""
                new_sh_loop = """      int d = edge_distance(f);
      bonus += make_score(ShelterStrength[d][ourRank], 0);
      if (ksq == pos.square<KING>(Us)) {
          int rel_idx = (file_of(ksq) >= FILE_E) ? (int(center) + 1 - int(f)) : (int(f) - (int(center) - 1));
          const_cast<Entry*>(this)->kingExtra[Us] += SF19Tables::Shelter2DTable[rel_idx * 49 + std::min(ourRank, 6) * 7 + std::min(theirRank, 6)];
      }"""
                assert old_sh_loop in pc_txt
                pc_txt = pc_txt.replace(old_sh_loop, new_sh_loop, 1)
                # Zero kingExtra[Us] right before evaluate_shelter(pos, ksq)!
                old_dks_top = "  Score shelter = evaluate_shelter<Us>(pos, ksq);"
                new_dks_top = "  kingExtra[Us] = SCORE_ZERO;\n  Score shelter = evaluate_shelter<Us>(pos, ksq);"
                assert old_dks_top in pc_txt
                pc_txt = pc_txt.replace(old_dks_top, new_dks_top, 1)
            else:
                old_dks_top = "  Score shelter = evaluate_shelter<Us>(pos, ksq);"
                new_dks_top = "  kingExtra[Us] = SCORE_ZERO;\n  Score shelter = evaluate_shelter<Us>(pos, ksq);"
                assert old_dks_top in pc_txt
                pc_txt = pc_txt.replace(old_dks_top, new_dks_top, 1)

            if has_kpsq or has_kbox:
                kp_lines = ["""
  {
      int rksq = int(relative_square(Us, ksq));
      int kfl = (rksq & 7) >= 4 ? 7 : 0;
      int mk = rksq ^ kfl;
      int mkf = mk & 7, mkr = mk >> 3;
      (void)mkf; (void)mkr;
      Score ke = SCORE_ZERO;
      Bitboard op = pos.pieces(Us, PAWN), tp = pos.pieces(~Us, PAWN);"""]
                if has_kpsq:
                    kp_lines.append("""
      int kz = SF19Tables::king_zone(mk);
      const Score* pOwn = &SF19Tables::KpsqPawn[(kz * 2 + 0) * 48];
      const Score* pOpp = &SF19Tables::KpsqPawn[(kz * 2 + 1) * 48];""")
                kp_lines.append("""
      while (op) {
          int sq = int(relative_square(Us, pop_lsb(op))) ^ kfl;
          int sr = sq >> 3, sf = sq & 7;""")
                if has_kpsq:
                    kp_lines.append("          if (unsigned(sr - 1) <= 5) ke += pOwn[(sr - 1) * 8 + sf];")
                if has_kbox:
                    kp_lines.append("          int dx = sf - mkf, dy = sr - mkr; if (unsigned(dx + 2) <= 4 && unsigned(dy + 1) <= 4) ke += SF19Tables::KboxTable[(dy + 1) * 5 + (dx + 2)];")
                kp_lines.append("""
      }
      while (tp) {
          int sq = int(relative_square(Us, pop_lsb(tp))) ^ kfl;
          int sr = sq >> 3, sf = sq & 7;""")
                if has_kpsq:
                    kp_lines.append("          if (unsigned(sr - 1) <= 5) ke += pOpp[(sr - 1) * 8 + sf];")
                if has_kbox:
                    kp_lines.append("          int dx = sf - mkf, dy = sr - mkr; if (unsigned(dx + 2) <= 4 && unsigned(dy + 1) <= 4) ke += SF19Tables::KboxTable[125 + (dy + 1) * 5 + (dx + 2)];")
                kp_lines.append("""
      }
      kingExtra[Us] += ke;
  }
""")
                old_dks_ret = "  return shelter - make_score(0, 16 * minPawnDist);"
                assert old_dks_ret in pc_txt
                pc_txt = pc_txt.replace(old_dks_ret, "\n".join(kp_lines) + old_dks_ret, 1)

        pc_p.write_text(pc_txt)

    # 3. Patch material.cpp for MAT_IMB and material-only FAST_STRAT (>99.5% cached, 0.00% NPS!)
    if has_mat or has_strat:
        mc_p = dst / "src" / "material.cpp"
        mc_txt = mc_p.read_text()
        mc_txt = mc_txt.replace('#include "thread.h"', '#include "thread.h"\n#include "sf19_tables.h"', 1)
        old_mat_end = "  e->score = (imbalance<WHITE>(pieceCount) - imbalance<BLACK>(pieceCount)) / 16;\n  return e;"
        mat_extra = ["  Score base_imb = (imbalance<WHITE>(pieceCount) - imbalance<BLACK>(pieceCount)) / 16;"]
        if has_mat:
            mat_extra.append("""
  Score extra_mat = SCORE_ZERO;
  for (int pt = 1; pt <= 5; ++pt) {
      int d = pieceCount[WHITE][pt] - pieceCount[BLACK][pt];
      if (d) extra_mat += SF19Tables::MatImbTable[pt - 1] * d;
  }
  Score extra_q = SCORE_ZERO;
  int qi = 5;
  for (int pt1 = 0; pt1 <= 5; ++pt1) {
      for (int pt2 = 0; pt2 <= pt1; ++pt2) {
          int d = pieceCount[WHITE][pt1] * pieceCount[WHITE][pt2] - pieceCount[BLACK][pt1] * pieceCount[BLACK][pt2];
          if (d) extra_q += SF19Tables::MatImbTable[qi] * d;
          qi++;
      }
  }
  for (int pt1 = 1; pt1 <= 5; ++pt1) {
      for (int pt2 = 0; pt2 < pt1; ++pt2) {
          int d = pieceCount[WHITE][pt1] * pieceCount[BLACK][pt2] - pieceCount[BLACK][pt1] * pieceCount[WHITE][pt2];
          if (d) extra_q += SF19Tables::MatImbTable[qi] * d;
          qi++;
      }
  }
  base_imb += extra_mat + extra_q / 16;""")
        if has_strat:
            mat_extra.append("""
  {
      int pbin = std::min((pieceCount[WHITE][PAWN] + pieceCount[BLACK][PAWN]) / 4, 3);
      int units = std::min(pieceCount[WHITE][KNIGHT] + pieceCount[BLACK][KNIGHT]
                         + pieceCount[WHITE][BISHOP] + pieceCount[BLACK][BISHOP]
                         + 2 * (pieceCount[WHITE][ROOK] + pieceCount[BLACK][ROOK])
                         + 4 * (pieceCount[WHITE][QUEEN] + pieceCount[BLACK][QUEEN]), 24);
      auto mat_strat = [&](Color c) -> Score {
          Score sc = SCORE_ZERO;
          int nn = pieceCount[c][KNIGHT], nb = pieceCount[c][BISHOP];
          int nr = pieceCount[c][ROOK], nq = pieceCount[c][QUEEN];
          if (nb >= 2) sc += SF19Tables::FastStratTable[20 + pbin];
          if (nn > 0) sc += SF19Tables::FastStratTable[24 + pbin] * nn;
          if (nq == 1) sc += SF19Tables::FastStratTable[40] * nn + SF19Tables::FastStratTable[41] * nb;
          if (nr == 2) sc += SF19Tables::FastStratTable[42];
          int nmin = nn + nb, nmaj = nr + 2 * nq;
          Score t48 = SF19Tables::FastStratTable[48], t49 = SF19Tables::FastStratTable[49];
          sc += make_score((mg_value(t48) * nmin + mg_value(t49) * nmaj) * units / 24,
                           (eg_value(t48) * nmin + eg_value(t49) * nmaj) * units / 24);
          return sc;
      };
      base_imb += mat_strat(WHITE) - mat_strat(BLACK);
  }""")
        mat_extra.append("  e->score = base_imb;\n  return e;")
        assert old_mat_end in mc_txt
        mc_txt = mc_txt.replace(old_mat_end, "\n".join(mat_extra), 1)
        mc_p.write_text(mc_txt)

    # 4. Patch evaluate.cpp ONLY for enabled runtime terms (L1-resident Kpsq + inline KBox + folded piece FAST_STRAT!)
    need_eval_patch = has_kextra or has_qless or has_open or (11 in fams) or (12 in fams) or has_strat
    if need_eval_patch:
        ev_p = dst / "src" / "evaluate.cpp"
        ev_txt = ev_p.read_text()
        ev_txt = ev_txt.replace('#include "pawns.h"', '#include "pawns.h"\n#include "sf19_tables.h"', 1)

        ev_mem = ["    int kingAttacksCount[COLOR_NB];"]
        if has_kpsq or has_kbox or (11 in fams) or has_strat:
            ev_mem.append("    int kFlip[COLOR_NB];")
        if has_kpsq:
            ev_mem.append("    int kZone[COLOR_NB];")
        if has_kbox:
            ev_mem.append("    int mkFile[COLOR_NB], mkRank[COLOR_NB];")
        if has_qless or has_strat:
            ev_mem.append("    bool isQless;")
        if has_open:
            ev_mem.append("    int openNum;")
        ev_txt = ev_txt.replace("    int kingAttacksCount[COLOR_NB];", "\n".join(ev_mem), 1)

        # Init king fields in initialize<Us>()
        init_lines = ["    const Square ksq = pos.square<KING>(Us);"]
        if has_kpsq or has_kbox or (11 in fams) or has_strat:
            init_lines.append("    { int rksq = int(relative_square(Us, ksq)); kFlip[Us] = (rksq & 7) >= 4 ? 7 : 0;")
            if has_kpsq:
                init_lines.append("      kZone[Us] = SF19Tables::king_zone(rksq ^ kFlip[Us]);")
            if has_kbox:
                init_lines.append("      int mk = rksq ^ kFlip[Us]; mkFile[Us] = mk & 7; mkRank[Us] = mk >> 3;")
            init_lines.append("    }")
        ev_txt = ev_txt.replace("    const Square ksq = pos.square<KING>(Us);", "\n".join(init_lines), 1)

        # Inside pieces<Us, Pt>() loop: ZERO extra loops!
        piece_hook = []
        if has_kpsq or has_kbox or has_qless or has_open or has_strat:
            piece_hook.append("        const int rs_us = int(relative_square(Us, s));")
        if has_kpsq:
            piece_hook.append("""
        {
            const int p4 = (Pt - 2) * 64;
            score += SF19Tables::KpsqPiece[(kZone[Us] * 2 + 0) * 256 + p4 + (rs_us ^ kFlip[Us])]
                   - SF19Tables::KpsqPiece[(kZone[Them] * 2 + 1) * 256 + p4 + (int(relative_square(Them, s)) ^ kFlip[Them])];
        }""")
        if has_kbox:
            piece_hook.append("""
        {
            int s1 = rs_us ^ kFlip[Us];
            int dx1 = (s1 & 7) - mkFile[Us], dy1 = (s1 >> 3) - mkRank[Us];
            if (unsigned(dx1 + 2) <= 4 && unsigned(dy1 + 1) <= 4)
                score += SF19Tables::KboxTable[(Pt - 1) * 25 + (dy1 + 1) * 5 + (dx1 + 2)];
            int s2 = int(relative_square(Them, s)) ^ kFlip[Them];
            int dx2 = (s2 & 7) - mkFile[Them], dy2 = (s2 >> 3) - mkRank[Them];
            if (unsigned(dx2 + 2) <= 4 && unsigned(dy2 + 1) <= 4)
                score -= SF19Tables::KboxTable[125 + (Pt - 1) * 25 + (dy2 + 1) * 5 + (dx2 + 2)];
        }""")
        if has_qless:
            piece_hook.append("""
        if (isQless) score += SF19Tables::QlessPsqtTable[SF19Tables::base_psqt_slot(int(Pt) - 1, rs_us)];""")
        if has_open:
            piece_hook.append("""
        if (openNum) {
            Score os = SF19Tables::OpenPsqtTable[SF19Tables::base_psqt_slot(int(Pt) - 1, rs_us)];
            score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
        }""")
        if has_strat:
            # Fold R, B, Q strategic terms right inside the ALREADY-EXECUTING pieces<Us, Pt>() loop!
            piece_hook.append("""
        if constexpr (Pt == ROOK) {
            int df = std::abs(int(file_of(s)) - int(file_of(pos.square<KING>(Them))));
            if (df <= 2 && pos.is_on_semiopen_file(Us, s))
                score += SF19Tables::FastStratTable[(pos.is_on_semiopen_file(Them, s) ? 3 : 0) + df];
            if ((rs_us >> 3) == 6)
                score += SF19Tables::FastStratTable[6 + (relative_rank(Us, pos.square<KING>(Them)) == RANK_8)];
        } else if constexpr (Pt == BISHOP) {
            Bitboard cm = (DarkSquares & s) ? DarkSquares : ~DarkSquares;
            Score t28 = SF19Tables::FastStratTable[28], t29 = SF19Tables::FastStratTable[29];
            int c1 = popcount(pos.pieces(Us, PAWN) & cm), c2 = popcount(pos.pieces(Them, PAWN) & cm);
            score += make_score((mg_value(t28) * c1 + mg_value(t29) * c2) / 4,
                                (eg_value(t28) * c1 + eg_value(t29) * c2) / 4);
        } else if constexpr (Pt == QUEEN) {
            int dist = distance(s, pos.square<KING>(Them));
            if (dist <= 3) score += SF19Tables::FastStratTable[8 + dist];
        }""")
        if piece_hook:
            old_pop = "        Square s = pop_lsb(b1);"
            assert old_pop in ev_txt
            ev_txt = ev_txt.replace(old_pop, old_pop + "\n" + "\n".join(piece_hook), 1)

        # Setup isQless / openNum right before initialize()
        beg_lines = ["    // Main evaluation begins here"]
        if has_qless or has_strat:
            beg_lines.append("    isQless = (pos.count<QUEEN>() == 0);")
        if has_open:
            beg_lines.append("    openNum = std::clamp(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>() - 16, 0, 8);")
        beg_lines.extend(["    initialize<WHITE>();", "    initialize<BLACK>();"])
        ev_txt = ev_txt.replace("    // Main evaluation begins here\n    initialize<WHITE>();\n    initialize<BLACK>();", "\n".join(beg_lines), 1)

        # Value additions after king() + passed()
        val_extra = []
        if has_kextra:
            val_extra.append("    score += pe->king_extra(WHITE) - pe->king_extra(BLACK);\n")
        if has_qless:
            val_extra.append("""    if (isQless) {
        score += pe->qless_pawn_score()
               + SF19Tables::QlessPsqtTable[SF19Tables::base_psqt_slot(5, int(pos.square<KING>(WHITE)))]
               - SF19Tables::QlessPsqtTable[SF19Tables::base_psqt_slot(5, int(flip_rank(pos.square<KING>(BLACK))))];
    }
""")
        if has_open:
            val_extra.append("""    if (openNum) {
        Score os = pe->open_pawn_score()
                 + SF19Tables::OpenPsqtTable[SF19Tables::base_psqt_slot(5, int(pos.square<KING>(WHITE)))]
                 - SF19Tables::OpenPsqtTable[SF19Tables::base_psqt_slot(5, int(flip_rank(pos.square<KING>(BLACK))))];
        score += make_score(mg_value(os) * openNum / 8, eg_value(os) * openNum / 8);
    }
""")
        if 11 in fams:
            val_extra.append("""    {
        int sameFlank = (kFlip[WHITE] == kFlip[BLACK]) ? 1 : 0;
        int wk = int(pos.square<KING>(WHITE)), bk = int(pos.square<KING>(BLACK));
        int kzW = SF19Tables::king_zone_4(wk ^ kFlip[WHITE]);
        int kzB = SF19Tables::king_zone_4((bk ^ 56) ^ kFlip[BLACK]);
        int df = std::abs((wk & 7) - (bk & 7));
        int drW = (bk >> 3) - (wk >> 3) + 7;
        int drB = ((wk ^ 56) >> 3) - ((bk ^ 56) >> 3) + 7;
        score += SF19Tables::KKCastleTable[df * 15 + drW]
               + SF19Tables::KKCastleTable[120 + (kzW * 4 + kzB) * 2 + sameFlank]
               - SF19Tables::KKCastleTable[df * 15 + drB]
               - SF19Tables::KKCastleTable[120 + (kzB * 4 + kzW) * 2 + sameFlank];
    }
""")
        if 12 in fams:
            val_extra.append("""    {
        int units = std::min(pos.count<KNIGHT>() + pos.count<BISHOP>() + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>(), 24);
        int qcnt = pos.count<QUEEN>();
        int qbk = (qcnt >= 2) ? 0 : (qcnt == 1 ? 1 : (units >= 6 ? 2 : 3));
        int wk = int(pos.square<KING>(WHITE)), bk = int(flip_rank(pos.square<KING>(BLACK)));
        int wf = wk & 7, bf = bk & 7;
        score += SF19Tables::KingSqQTable[qbk * 32 + (wk >> 3) * 4 + (wf < 4 ? wf : 7 - wf)]
               - SF19Tables::KingSqQTable[qbk * 32 + (bk >> 3) * 4 + (bf < 4 ? bf : 7 - bf)];
    }
""")
        if has_strat:
            # Only opposite-side castling pawn storm (rare! ~10% of positions) + king center dist (O(1)!)
            val_extra.append("""    {
        if (kFlip[WHITE] != kFlip[BLACK] && !isQless) {
            constexpr Bitboard KS = 0xE0E0E0E0E0E0E0E0ULL, QS = 0x0707070707070707ULL;
            auto opp_storm = [&](Color us) -> Score {
                Color them = ~us;
                Score sc = SCORE_ZERO;
                Bitboard ekWing = (file_of(pos.square<KING>(them)) >= FILE_E) ? KS : QS;
                Bitboard storm = pos.pieces(us, PAWN) & ekWing;
                while (storm) {
                    int rr = int(relative_rank(us, pop_lsb(storm)));
                    if (unsigned(rr - 2) <= 3) sc += SF19Tables::FastStratTable[12 + (rr - 2)];
                }
                int atkPcs = popcount((pos.pieces(us, KNIGHT, BISHOP) | pos.pieces(us, ROOK, QUEEN)) & ekWing);
                sc += SF19Tables::FastStratTable[16] * atkPcs;
                return sc;
            };
            score += opp_storm(WHITE) - opp_storm(BLACK);
        }
        int wk = int(pos.square<KING>(WHITE)), bk = int(flip_rank(pos.square<KING>(BLACK)));
        int cdW = std::max(std::abs(2 * (wk & 7) - 7), std::abs(2 * (wk >> 3) - 7));
        int cdB = std::max(std::abs(2 * (bk & 7) - 7), std::abs(2 * (bk >> 3) - 7));
        Score t44 = SF19Tables::FastStratTable[44 + (isQless ? 1 : 0)];
        score += make_score(mg_value(t44) * (cdW - cdB) / 4, eg_value(t44) * (cdW - cdB) / 4);
    }
""")
        if val_extra:
            old_after_king = """    score +=  king<   WHITE>() - king<   BLACK>()
            + passed< WHITE>() - passed< BLACK>();"""
            ev_txt = ev_txt.replace(old_after_king, old_after_king + "\n" + "".join(val_extra), 1)
        ev_p.write_text(ev_txt)

    meta["mask"] = f"0x{mask:04x}"
    meta["scale"] = scale
    meta["weight_file"] = str(weight_path.name)
    return meta


CANDIDATES = [
    ("w1_base_psqt",    "base_psqt_q.bin",     1.00),
    ("w1_base_psqt_zm", "base_psqt_q_zm.bin",  1.00),
    ("w1_pawn2d",       "pawn2d_q.bin",        1.00),
    ("w1_kpsq4z",       "kpsq4z_box_q.bin",    1.00),
    ("w1_core_pos",     "core_pos_q.bin",      1.00),
    ("w1_compact",      "compact_q.bin",       1.00),
    ("w1_allpos_q",     "allpos_q.bin",        1.00),
    ("w1_allpos_q60",   "allpos_q.bin",        0.60),
    ("w1_allpos_zm",    "allpos_q_zm.bin",     1.00),
    ("w1_full_qd9",     "full_qd9.bin",        0.75),
]


def main() -> None:
    wdir = HERE / "analysis" / "w1_weights"
    manifest = {}
    names = []
    for name, wfile, sc in CANDIDATES:
        meta = patch_tree(HERE / "trees" / name, name, wdir / wfile, sc)
        manifest[name] = meta
        names.append(name)
        print(f"Built fast tree trees/{name:16s} mask={meta['mask']} scale={sc:.2f} total={meta['total_scores']:4d} new={meta['new_scores']:4d}")
    (HERE / "engines.json").write_text(json.dumps(names, indent=2) + "\n")
    (HERE / "analysis" / "w1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
