// tools/extract_mech_v2.cpp — Fast 4-thread Wave 2 CSR mechanistic feature extractor over 1.4M corpus_v7.
// Uses tools/mech_defs_v2.h (12 clean blocks, 18,644 slots). Zero magic attacks_bb in FAST_RAYS!
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
#include "evaluate.h"
#include "material.h"
#include "misc.h"
#include "pawns.h"
#include "position.h"
#include "psqt.h"
#include "thread.h"
#include "uci.h"
#include "mech_defs_v2.h"

using namespace Stockfish;
using namespace Stockfish::MechV2;

static constexpr int TempoByUnits[25] = {
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 54, 54
};

struct RowBuf {
    int16_t acc[TOTAL_SLOTS];
    uint16_t touched[2048];
    int n_touched = 0;

    inline void add(int blk, int slot, int delta) {
        if (slot < 0 || delta == 0) return;
        assert(blk >= 0 && blk < B_NB && slot < BLK_SIZES[blk]);
        int gid = BLK_OFFSETS[blk] + slot;
        if (acc[gid] == 0) {
            assert(n_touched < 2048);
            touched[n_touched++] = uint16_t(gid);
        }
        acc[gid] += int16_t(delta);
    }
    void flush(std::vector<uint16_t>& out_idx, std::vector<int8_t>& out_val) {
        std::sort(touched, touched + n_touched);
        for (int i = 0; i < n_touched; ++i) {
            uint16_t g = touched[i];
            int16_t v = acc[g];
            if (v != 0) {
                out_idx.push_back(g);
                out_val.push_back(int8_t(std::clamp<int>(v, -127, 127)));
            }
            acc[g] = 0;
        }
        n_touched = 0;
    }
};

static void extract_v2(const Position& pos, const Pawns::Entry* pe, RowBuf& rb) {
    const Bitboard occ = pos.pieces();
    const int totalPcs = popcount(occ);
    const int wQ = pos.count<QUEEN>(WHITE), bQ = pos.count<QUEEN>(BLACK);
    const int qcnt = wQ + bQ;
    const int wR = pos.count<ROOK>(WHITE),  bR = pos.count<ROOK>(BLACK);
    const int wM = pos.count<KNIGHT>(WHITE) + pos.count<BISHOP>(WHITE);
    const int bM = pos.count<KNIGHT>(BLACK) + pos.count<BISHOP>(BLACK);
    const int units = std::min(wM + bM + 2 * (wR + bR) + 4 * qcnt, 24);
    const Square wk = pos.square<KING>(WHITE), bk = pos.square<KING>(BLACK);

    // Precompute SF16 classical attackedBy (identical to evaluate.cpp!)
    Bitboard att[COLOR_NB][PIECE_TYPE_NB];
    for (int ci = 0; ci < 2; ++ci) {
        Color us = Color(ci);
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) att[us][pt] = 0;
        att[us][PAWN] = pe->pawn_attacks(us);
        Bitboard b = pos.pieces(us, KNIGHT); while (b) att[us][KNIGHT] |= attacks_bb<KNIGHT>(pop_lsb(b));
        b = pos.pieces(us, BISHOP); while (b) att[us][BISHOP] |= attacks_bb<BISHOP>(pop_lsb(b), occ ^ pos.pieces(QUEEN));
        b = pos.pieces(us, ROOK);   while (b) att[us][ROOK]   |= attacks_bb<ROOK>(pop_lsb(b), occ ^ pos.pieces(QUEEN) ^ pos.pieces(us, ROOK));
        b = pos.pieces(us, QUEEN);  while (b) att[us][QUEEN]  |= attacks_bb<QUEEN>(pop_lsb(b), occ);
    }

    // -----------------------------------------------------------------------
    // B0: BASE_PSQT (176) & B10: PHASE_NL (528, mutually exclusive!)
    // -----------------------------------------------------------------------
    const int phReg = phase_nl_regime(totalPcs, wQ, bQ, units);
    {
        Bitboard b = occ ^ pos.pieces(KING);
        while (b) {
            Square sq = pop_lsb(b);
            Piece pc = pos.piece_on(sq);
            Color c = color_of(pc);
            int pt0 = int(type_of(pc)) - 1;
            int rsq = (c == WHITE) ? int(sq) : (int(sq) ^ 56);
            int sgn = (c == WHITE) ? 1 : -1;
            int sl = base_psqt_slot(pt0, rsq);
            if (sl >= 0 && sl < 176) {
                rb.add(B_BASE_PSQT, sl, sgn);
                if (phReg >= 0) rb.add(B_PHASE_NL, phReg * 176 + sl, sgn);
            }
        }
    }

    // -----------------------------------------------------------------------
    // B1: PP_SYM_FULL (972: df=0,1,2,3+) & B2: PP_KFLANK_ASYM (102, zero-cliff!)
    // -----------------------------------------------------------------------
    for (int ci = 0; ci < 2; ++ci) {
        Color us = Color(ci), them = ~us;
        int sgn = (us == WHITE) ? 1 : -1;
        int kf = file_of(pos.square<KING>(us));
        int k_dir = (kf >= FILE_F) ? +1 : (kf <= FILE_C ? -1 : 0); // zero cliff on d/e!
        Bitboard ownP = pos.pieces(us, PAWN), oppP = pos.pieces(them, PAWN);

        Bitboard b1 = ownP;
        while (b1) {
            Square s1 = pop_lsb(b1);
            int rs1 = (us == WHITE) ? int(s1) : (int(s1) ^ 56);
            int f1 = rs1 & 7, r1 = (rs1 >> 3) - 1;
            if (r1 < 0 || r1 > 5) continue;

            // Own-Own pairs (ALL df = 0..7!)
            Bitboard b2 = b1;
            while (b2) {
                Square s2 = pop_lsb(b2);
                int rs2 = (us == WHITE) ? int(s2) : (int(s2) ^ 56);
                int f2 = rs2 & 7, r2 = (rs2 >> 3) - 1;
                if (r2 < 0 || r2 > 5) continue;
                rb.add(B_PP_SYM, pp_sym_oo_slot(f1, r1, f2, r2), sgn);
                if (k_dir != 0) {
                    int df = std::abs(f1 - f2);
                    int ws = pp_kflk_wing_sign(f1, f2);
                    if (df <= 2 && ws != 0)
                        rb.add(B_PP_KFLANK, pp_kflk_oo_slot(df, r1, r2), sgn * k_dir * ws);
                }
            }
            // Own-Opp pairs (ALL df = 0..7!)
            Bitboard bo = oppP;
            while (bo) {
                Square s2 = pop_lsb(bo);
                int rs2 = (us == WHITE) ? int(s2) : (int(s2) ^ 56);
                int f2 = rs2 & 7, r2 = (rs2 >> 3) - 1;
                if (r2 < 0 || r2 > 5) continue;
                rb.add(B_PP_SYM, pp_sym_op_slot(f1, r1, f2, r2), sgn);
                if (k_dir != 0) {
                    int df = std::abs(f1 - f2);
                    int ws = pp_kflk_wing_sign(f1, f2);
                    if (df <= 2 && ws != 0)
                        rb.add(B_PP_KFLANK, pp_kflk_op_slot(df, r1, r2), sgn * k_dir * ws);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // B3: KING_Q6 + KING_EXP_HEAVY + PLANE10 KING_KING (374)
    // -----------------------------------------------------------------------
    {
        int rwk = int(wk), rbk = int(bk) ^ 56;
        int wkr = rwk >> 3, wkf = rwk & 7, bkr = rbk >> 3, bkf = rbk & 7;
        int efw = wkf < 4 ? wkf : 7 - wkf, efb = bkf < 4 ? bkf : 7 - bkf;
        int regW = king_q6_regime(wQ, bQ, units);
        int regB = king_q6_regime(bQ, wQ, units);
        rb.add(B_KING_Q6, regW * 32 + wkr * 4 + efw, +1);
        rb.add(B_KING_Q6, regB * 32 + bkr * 4 + efb, -1);

        int kzW = king_zone_8(wkr, wkf), kzB = king_zone_8(bkr, bkf);
        rb.add(B_KING_Q6, 192 + kzW * 5 + 0, bQ > 0 ? 1 : 0);
        rb.add(B_KING_Q6, 192 + kzW * 5 + 1, bR);
        rb.add(B_KING_Q6, 192 + kzW * 5 + 2, bM);
        rb.add(B_KING_Q6, 192 + kzW * 5 + 3, wQ > 0 ? 1 : 0);
        rb.add(B_KING_Q6, 192 + kzW * 5 + 4, wR);

        rb.add(B_KING_Q6, 192 + kzB * 5 + 0, -(wQ > 0 ? 1 : 0));
        rb.add(B_KING_Q6, 192 + kzB * 5 + 1, -wR);
        rb.add(B_KING_Q6, 192 + kzB * 5 + 2, -wM);
        rb.add(B_KING_Q6, 192 + kzB * 5 + 3, -(bQ > 0 ? 1 : 0));
        rb.add(B_KING_Q6, 192 + kzB * 5 + 4, -bR);

        int sameFlk = ((wkf >= 4) == (bkf >= 4)) ? 1 : 0;
        rb.add(B_KING_Q6, 232 + (kzW * 8 + kzB) * 2 + sameFlk, +1);
        rb.add(B_KING_Q6, 232 + (kzB * 8 + kzW) * 2 + sameFlk, -1);

        int kkDist = distance(wk, bk);
        if (kkDist >= 1 && kkDist <= 7) {
            int pDiff = pos.count<PAWN>(WHITE) - pos.count<PAWN>(BLACK);
            if (pDiff > 0)      rb.add(B_KING_Q6, 360 + (kkDist - 1), +1);
            else if (pDiff < 0) rb.add(B_KING_Q6, 360 + (kkDist - 1), -1);
            Value npmDiff = pos.non_pawn_material(WHITE) - pos.non_pawn_material(BLACK);
            if (npmDiff > 0)      rb.add(B_KING_Q6, 367 + (kkDist - 1), +1);
            else if (npmDiff < 0) rb.add(B_KING_Q6, 367 + (kkDist - 1), -1);
        }
    }

    // -----------------------------------------------------------------------
    // B4 (CW), B5 (K10Z), B6 (K12Z), B7 (KPAWN_FULL), B8 (KREL_NP), B9 (KBOX7+DIST)
    // -----------------------------------------------------------------------
    for (int ci = 0; ci < 2; ++ci) {
        Color us = Color(ci), them = ~us;
        int sgn = (us == WHITE) ? 1 : -1;
        Square ksq = pos.square<KING>(us);
        int rksq = (us == WHITE) ? int(ksq) : (int(ksq) ^ 56);
        int kr = rksq >> 3, kf = rksq & 7;
        int hflip = (kf >= 4) ? 7 : 0;
        int mkf = kf ^ hflip, mkr = kr;
        int z10 = king_zone_10(kr, kf);
        int z12 = king_zone_12(kr, kf);
        int z16 = king_zone_16(kr, kf);
        int z6q = king_zone_6_oppq(kr, kf);
        int cw_dir = (kf >= 5) ? 1 : (kf <= 2 ? -1 : 0);
        int oppQ = (pos.count<QUEEN>(them) > 0) ? 1 : 0;

        Bitboard b = occ ^ pos.pieces(KING);
        while (b) {
            Square sq = pop_lsb(b);
            Piece pc = pos.piece_on(sq);
            int is_opp = (color_of(pc) == us) ? 0 : 1;
            int pt = int(type_of(pc));
            int pt0 = pt - 1;
            int rsq = (us == WHITE) ? int(sq) : (int(sq) ^ 56);
            int r = rsq >> 3, f = rsq & 7;

            if (cw_dir != 0) {
                int ef = f < 4 ? f : 7 - f;
                int wsign = (f >= 4) ? 1 : -1;
                rb.add(B_CASTLED_W, cw_slot_304(is_opp, pt0, r, ef), sgn * cw_dir * wsign);
            }

            int msq = rsq ^ hflip;
            int ksl = kpsq_slot_608(is_opp, pt0, msq);
            if (ksl >= 0) {
                rb.add(B_K10Z, z10 * 608 + ksl, sgn);
                rb.add(B_K12Z, z12 * 608 + ksl, sgn);
                rb.add(B_K16Z, z16 * 608 + ksl, sgn);
                if (oppQ) rb.add(B_K6Z_OPPQ, z6q * 608 + ksl, sgn);
            }

            int dx = (msq & 7) - mkf, dy = (msq >> 3) - mkr;
            if (pt == PAWN) {
                rb.add(B_KPAWN_FULL, kpawn_full_slot(is_opp, dx, dy), sgn);
                if (oppQ) rb.add(B_KPAWN_FULL, kpawn_5x5q_slot(is_opp, dx, dy), sgn);
            } else {
                rb.add(B_KREL_NP, krel_np_full_slot(is_opp, pt, dx, dy), sgn);
                if (oppQ) rb.add(B_KREL_NP, krel_np_5x5q_slot(is_opp, pt, dx, dy), sgn);
                rb.add(B_KBOX7_DIST, kbox7_np_slot(oppQ, is_opp, pt, dx, dy), sgn);
                rb.add(B_KBOX7_DIST, kdist_np_slot(is_opp, pt, std::max(std::abs(dx), std::abs(dy))), sgn);
            }
        }
    }

    // -----------------------------------------------------------------------
    // B11: FAST_STRUCT_RAYS (116 slots) — ZERO magic attacks_bb calls!!
    //   Reuses ONLY bitboards SF16 already has (pos.pieces, pe, attackedBy)!
    //   0..11  : Own R -> Own P same-file distance dy = rP - rR in [-6..-1, +1..+6] (03_fullthreats!)
    //   12..23 : Own R -> Opp P same-file distance dy = rP - rR in [-6..-1, +1..+6] (Tarrasch!)
    //   24..31 : Rook open/semi-open file (back/inv), aligned with enemy king file (df=0,1), 7th/8th vs back-rank king
    //   32..43 : Own B -> Own P (using attackedBy[Us][BISHOP] & ownP! ZERO magic!): r2..r7 x (behind vs ahead) -> 6 behind + 2 ahead + 4 B-on-oppP (non-tactical long range)
    //   44..59 : Bishop Square-Color Complex (L1 Gate 420 BCOL!): ownP/cenP/blockedP on B-color (single vs pair: 6), oppP on B-color (unopp vs opp: 4), unopposed B bonuses (6)
    //   60..83 : Pawn-Anchored Outposts P+N/B/R/Q (r3..r7: 20) + safe-from-opp-span (4)
    //   84..99 : Heavy Batteries via attackedBy[Us][ROOK] (ZERO magic!): R+R file/rank (8), Q+R file/rank (8)
    //   100..107: N & Q defending own pawns via attackedBy (low r2-4 vs r5 vs r6 vs r7: 4+4)
    //   108..115: L1 Bilinear Hessian #1 Blockade: N / B directly in front of enemy pawn (r3..r6: 4+4)
    // -----------------------------------------------------------------------
    for (int ci = 0; ci < 2; ++ci) {
        Color us = Color(ci), them = ~us;
        int sgn = (us == WHITE) ? 1 : -1;
        Bitboard ownP = pos.pieces(us, PAWN), oppP = pos.pieces(them, PAWN);
        Bitboard ownN = pos.pieces(us, KNIGHT), ownB = pos.pieces(us, BISHOP);
        Bitboard ownR = pos.pieces(us, ROOK),   ownQ = pos.pieces(us, QUEEN);
        Square oppK = pos.square<KING>(them);
        int oppKr = relative_rank(us, oppK), oppKf = file_of(oppK);

        // 0..31: Exact Tarrasch Distance-Law Rook-Pawn & File Alignment (ZERO magic!)
        Bitboard br = ownR;
        while (br) {
            Square sq = pop_lsb(br);
            int r = relative_rank(us, sq); // 0..7
            int f = file_of(sq);
            Bitboard fbb = file_bb(sq);
            Bitboard fp = ownP & fbb;
            Bitboard ep = oppP & fbb;
            if (fp) {
                Bitboard ahead = fp & forward_file_bb(us, sq);
                if (ahead) {
                    int pr = relative_rank(us, (us == WHITE) ? lsb(ahead) : msb(ahead));
                    int dy = pr - r; // +1..+6
                    if (dy >= 1 && dy <= 6) rb.add(B_FAST_RAYS, 6 + (dy - 1), sgn);
                }
                Bitboard behind = fp & forward_file_bb(them, sq);
                if (behind) {
                    int pr = relative_rank(us, (us == WHITE) ? msb(behind) : lsb(behind));
                    int dy = pr - r; // -6..-1
                    if (dy >= -6 && dy <= -1) rb.add(B_FAST_RAYS, 0 + (dy + 6), sgn);
                }
            }
            if (ep) {
                Bitboard ahead = ep & forward_file_bb(us, sq);
                if (ahead) {
                    int pr = relative_rank(us, (us == WHITE) ? lsb(ahead) : msb(ahead));
                    int dy = pr - r; // +1..+6
                    if (dy >= 1 && dy <= 6) rb.add(B_FAST_RAYS, 18 + (dy - 1), sgn);
                }
                Bitboard behind = ep & forward_file_bb(them, sq);
                if (behind) {
                    int pr = relative_rank(us, (us == WHITE) ? msb(behind) : lsb(behind));
                    int dy = pr - r; // -6..-1 (Tarrasch rook behind enemy pawn!)
                    if (dy >= -6 && dy <= -1) rb.add(B_FAST_RAYS, 12 + (dy + 6), sgn);
                }
            }
            if (!fp && !ep)      rb.add(B_FAST_RAYS, r >= 4 ? 25 : 24, sgn);
            else if (!fp && ep)  rb.add(B_FAST_RAYS, r >= 4 ? 27 : 26, sgn);
            int dfk = std::abs(f - oppKf);
            if (dfk == 0 && !fp)      rb.add(B_FAST_RAYS, !ep ? 28 : 29, sgn);
            else if (dfk == 1 && !fp) rb.add(B_FAST_RAYS, 30, sgn);
            if (r >= 6 && oppKr == 7) rb.add(B_FAST_RAYS, 31, sgn);
        }

        // 32..59: Bishop-Pawn Diagonal (via attackedBy! ZERO magic!) + Bishop Square-Color Complex (Gate 420!)
        if (ownB) {
            Bitboard bAtt = att[us][BISHOP];
            // Own pawns touched by our bishop(s)
            Bitboard bpH = bAtt & ownP;
            while (bpH) {
                Square psq = pop_lsb(bpH);
                int pr = relative_rank(us, psq); // 1..6
                // Check if pawn is defended by bishop from behind vs ahead (for single bishop exact; for 2 bishops check behind)
                Bitboard behindP = ownB & forward_ranks_bb(them, psq);
                if (behindP) rb.add(B_FAST_RAYS, 32 + (pr - 1), sgn); // 32..37: B behind own pawn r2..r7
                else         rb.add(B_FAST_RAYS, pr <= 4 ? 38 : 39, sgn); // 38..39: B ahead of own pawn
            }
            // Non-tactical long-range enemy pawns on bishop ray (exclude pawns directly attacking our bishop!)
            Bitboard oppP_safe = oppP & ~((us == WHITE) ? shift<NORTH>(ownB) : shift<SOUTH>(ownB));
            Bitboard boH = bAtt & oppP_safe & ~att[them][PAWN]; // unanchored enemy pawns hit by B!
            if (boH) {
                Bitboard boLow = boH & ((us == WHITE) ? (Rank2BB|Rank3BB|Rank4BB) : (Rank7BB|Rank6BB|Rank5BB));
                Bitboard boHi  = boH ^ boLow;
                if (boLow) rb.add(B_FAST_RAYS, 40, sgn * popcount(boLow));
                if (boHi)  rb.add(B_FAST_RAYS, 41, sgn * popcount(boHi));
            }
            // Defended enemy pawns on bishop ray (positional pressure!)
            Bitboard boDef = bAtt & oppP & att[them][PAWN];
            if (boDef) rb.add(B_FAST_RAYS, 42, sgn * popcount(boDef));
            if (more_than_one(ownB)) rb.add(B_FAST_RAYS, 43, sgn); // bishop pair synergy anchor

            // L1 Gate 420 Square-Color Parity (44..59)
            Bitboard oppB = pos.pieces(them, BISHOP);
            Bitboard ownBlockedP = ownP & (them == WHITE ? shift<NORTH>(occ) : shift<SOUTH>(occ));
            constexpr Bitboard CenterFiles = FileCBB | FileDBB | FileEBB | FileFBB;
            int nOwnB = popcount(ownB);
            Bitboard bb = ownB;
            while (bb) {
                Square sq = pop_lsb(bb);
                Bitboard colBB = (DarkSquares & sq) ? DarkSquares : ~DarkSquares;
                int baseOff = (nOwnB == 1) ? 44 : 47;
                rb.add(B_FAST_RAYS, baseOff + 0, sgn * popcount(ownP & colBB));
                rb.add(B_FAST_RAYS, baseOff + 1, sgn * popcount(ownP & colBB & CenterFiles));
                rb.add(B_FAST_RAYS, baseOff + 2, sgn * popcount(ownBlockedP & colBB));
                bool unopp = !(oppB & colBB);
                int oppOff = unopp ? 50 : 52;
                rb.add(B_FAST_RAYS, oppOff + 0, sgn * popcount(oppP & colBB));
                rb.add(B_FAST_RAYS, oppOff + 1, sgn * popcount(oppP & colBB & CenterFiles));
                if (unopp) {
                    rb.add(B_FAST_RAYS, 54, sgn);
                    if (colBB & oppK) rb.add(B_FAST_RAYS, 55, sgn);
                    rb.add(B_FAST_RAYS, 56, sgn * popcount(attacks_bb<KING>(oppK) & colBB & ~att[them][PAWN]));
                    rb.add(B_FAST_RAYS, 57, sgn * popcount(oppP & ~colBB));
                    rb.add(B_FAST_RAYS, qcnt > 0 ? 58 : 59, sgn);
                }
            }
        }

        // 60..83: Pawn-Anchored Outposts (P+N/B/R/Q)
        {
            Bitboard pAtt = att[us][PAWN];
            Bitboard oppSpan = pe->pawn_attacks_span(them);
            auto add_anch = [&](Bitboard pcs, int off5, int safeSlot) {
                Bitboard h = pcs & pAtt;
                while (h) {
                    Square sq = pop_lsb(h);
                    int r = relative_rank(us, sq);
                    if (r >= 2 && r <= 6) {
                        rb.add(B_FAST_RAYS, off5 + (r - 2), sgn);
                        if (r >= 3 && r <= 5 && !(oppSpan & sq))
                            rb.add(B_FAST_RAYS, safeSlot, sgn);
                    }
                }
            };
            add_anch(ownN, 60, 80);
            add_anch(ownB, 65, 81);
            add_anch(ownR, 70, 82);
            add_anch(ownQ, 75, 83);
        }

        // 84..99: Heavy Batteries via ALREADY-COMPUTED attackedBy[Us][ROOK] (ZERO magic!)
        {
            auto rb4f = [](int maxr) { return maxr <= 3 ? 0 : (maxr == 4 ? 1 : (maxr == 5 ? 2 : 3)); };
            auto rb4r = [](int r)    { return r <= 1 ? 0 : (r <= 4 ? 1 : (r == 5 ? 2 : 3)); };
            Bitboard rAtt = att[us][ROOK];
            if (more_than_one(ownR) && (rAtt & ownR)) {
                Square r1 = lsb(ownR), r2 = msb(ownR);
                int rr1 = relative_rank(us, r1), rr2 = relative_rank(us, r2);
                if (file_of(r1) == file_of(r2))      rb.add(B_FAST_RAYS, 84 + rb4f(std::max(rr1, rr2)), sgn);
                else if (rank_of(r1) == rank_of(r2)) rb.add(B_FAST_RAYS, 88 + rb4r(rr1), sgn);
            }
            if (ownQ && (rAtt & ownQ)) {
                Square qsq = lsb(ownQ);
                int rq = relative_rank(us, qsq);
                Bitboard bqr = ownR & (file_bb(qsq) | rank_bb(qsq));
                while (bqr) {
                    Square rsq = pop_lsb(bqr);
                    int rr = relative_rank(us, rsq);
                    if (file_of(qsq) == file_of(rsq))      rb.add(B_FAST_RAYS, 92 + rb4f(std::max(rq, rr)), sgn);
                    else if (rank_of(qsq) == rank_of(rsq)) rb.add(B_FAST_RAYS, 96 + rb4r(rq), sgn);
                }
            }
        }

        // 100..107: N & Q defending own pawns (via attackedBy!)
        {
            auto add_sup = [&](Bitboard ab, int off4) {
                Bitboard h = ab & ownP;
                while (h) {
                    int r = relative_rank(us, pop_lsb(h));
                    rb.add(B_FAST_RAYS, off4 + (r <= 3 ? 0 : (r == 4 ? 1 : (r == 5 ? 2 : 3))), sgn);
                }
            };
            add_sup(att[us][KNIGHT], 100);
            add_sup(att[us][QUEEN],  104);
        }

        // 108..115: L1 Bilinear Hessian #1 Blockade: N / B directly in front of enemy pawn!
        {
            Bitboard oppP_front = (us == WHITE ? shift<SOUTH>(oppP) : shift<NORTH>(oppP));
            Bitboard nBlk = ownN & oppP_front;
            while (nBlk) { int r = relative_rank(us, pop_lsb(nBlk)); if (r >= 2 && r <= 5) rb.add(B_FAST_RAYS, 108 + (r - 2), sgn); }
            Bitboard bBlk = ownB & oppP_front;
            while (bBlk) { int r = relative_rank(us, pop_lsb(bBlk)); if (r >= 2 && r <= 5) rb.add(B_FAST_RAYS, 112 + (r - 2), sgn); }
        }
    }
}

static int compute_sf16_scale_factor(const Position& pos, Material::Entry* me, Pawns::Entry* pe, int v_white) {
    Color strongSide = v_white > 0 ? WHITE : BLACK;
    int sf = me->scale_factor(pos, strongSide);
    if (sf == SCALE_FACTOR_NORMAL) {
        bool pawnsOnBothFlanks = (pos.pieces(PAWN) & QueenSide) && (pos.pieces(PAWN) & KingSide);
        if (pos.opposite_bishops()) {
            if (pos.non_pawn_material(WHITE) == BishopValueMg && pos.non_pawn_material(BLACK) == BishopValueMg)
                sf = 18 + 4 * popcount(pe->passed_pawns(strongSide));
            else
                sf = 22 + 3 * pos.count<ALL_PIECES>(strongSide);
        } else if (pos.non_pawn_material(WHITE) == RookValueMg
                && pos.non_pawn_material(BLACK) == RookValueMg
                && pos.count<PAWN>(strongSide) - pos.count<PAWN>(~strongSide) <= 1
                && bool(KingSide & pos.pieces(strongSide, PAWN)) != bool(QueenSide & pos.pieces(strongSide, PAWN))
                && (attacks_bb<KING>(pos.square<KING>(~strongSide)) & pos.pieces(~strongSide, PAWN))) {
            sf = 36;
        } else if (pos.count<QUEEN>() == 1) {
            sf = 37 + 3 * (pos.count<QUEEN>(WHITE) == 1
                         ? pos.count<BISHOP>(BLACK) + pos.count<KNIGHT>(BLACK)
                         : pos.count<BISHOP>(WHITE) + pos.count<KNIGHT>(WHITE));
        } else {
            sf = std::min(sf, 36 + 7 * pos.count<PAWN>(strongSide)) - 4 * !pawnsOnBothFlanks;
        }
        sf -= 4 * !pawnsOnBothFlanks;
    }
    return sf;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: extract_mech_v2 <fens> <out_pref> [threads=4]\n"; return 1; }
    std::string fen_path = argv[1], out_pref = argv[2];
    int nthreads = argc >= 4 ? std::min(4, std::stoi(argv[3])) : 4;

    UCI::init(Options); Bitboards::init(); Position::init(); PSQT::init();
    Bitbases::init(); Endgames::init(); Eval::useNNUE = false;
    Threads.set(nthreads);

    std::vector<std::string> fens;
    fens.reserve(1400000);
    {
        std::ifstream ifs(fen_path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            auto tab = line.find('\t');
            if (tab != std::string::npos) line = line.substr(0, tab);
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) fens.push_back(std::move(line));
        }
    }
    size_t N = fens.size();
    std::cerr << "Loaded " << N << " FENs. Extracting V2 (" << B_NB << " blocks, " << TOTAL_SLOTS << " slots) on " << nthreads << " threads...\n";

    std::vector<float> base_out(N * 6, 0.0f);
    struct ChunkOut { std::vector<int32_t> row_nnz; std::vector<uint16_t> idx; std::vector<int8_t> val; };
    std::vector<ChunkOut> chunks(nthreads);

    auto worker = [&](int tid) {
        size_t lo = (N * tid) / nthreads, hi = (N * (tid + 1)) / nthreads;
        auto& co = chunks[tid];
        co.row_nnz.resize(hi - lo, 0);
        co.idx.reserve((hi - lo) * 240);
        co.val.reserve((hi - lo) * 240);
        Thread* th = *(Threads.begin() + tid);
        StateInfo st;
        Position pos;
        RowBuf rb;
        std::fill(std::begin(rb.acc), std::end(rb.acc), 0);

        for (size_t i = lo; i < hi; ++i) {
            pos.set(fens[i], false, &st, th);
            int wsign = (pos.side_to_move() == WHITE) ? 1 : -1;
            int r50 = pos.rule50_count();
            if (pos.checkers()) { base_out[i*6+0]=0; base_out[i*6+5]=float(wsign); continue; }
            Material::Entry* me = Material::probe(pos);
            if (me->specialized_eval_exists()) { base_out[i*6+0]=0; base_out[i*6+5]=float(wsign); continue; }
            Pawns::Entry* pe = Pawns::probe(pos);
            Value v_stm = Eval::evaluate(pos);
            int units = std::min(pos.count<KNIGHT>() + pos.count<BISHOP>()
                               + 2 * pos.count<ROOK>() + 4 * pos.count<QUEEN>(), 24);
            double v_white = double(wsign) * (double(v_stm) - double(TempoByUnits[units]) * (200.0 - r50) / 214.0);
            int ph = int(me->game_phase());
            int sf = compute_sf16_scale_factor(pos, me, pe, int(std::round(v_white)));

            base_out[i*6+0] = 1.0f;
            base_out[i*6+1] = float(v_white);
            base_out[i*6+2] = float(ph);
            base_out[i*6+3] = float(sf);
            base_out[i*6+4] = float(r50);
            base_out[i*6+5] = float(wsign);

            size_t before = co.idx.size();
            extract_v2(pos, pe, rb);
            rb.flush(co.idx, co.val);
            co.row_nnz[i - lo] = int32_t(co.idx.size() - before);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    std::vector<int64_t> indptr(N + 1, 0);
    int64_t cur = 0; size_t row = 0;
    for (int t = 0; t < nthreads; ++t)
        for (int32_t nnz : chunks[t].row_nnz) { cur += nnz; indptr[++row] = cur; }
    std::cerr << "V2 CSR nonzeros: " << cur << " (avg " << (double(cur) / N) << " nnz/row, "
              << (cur * 3.0 / (1024.0 * 1024.0)) << " MiB).\n";

    { std::ofstream f(out_pref + "_base.f32", std::ios::binary); f.write(reinterpret_cast<const char*>(base_out.data()), base_out.size() * sizeof(float)); }
    { std::ofstream f(out_pref + "_indptr.i64", std::ios::binary); f.write(reinterpret_cast<const char*>(indptr.data()), indptr.size() * sizeof(int64_t)); }
    {
        std::ofstream fi(out_pref + "_idx.u16", std::ios::binary), fv(out_pref + "_val.i8", std::ios::binary);
        for (int t = 0; t < nthreads; ++t) {
            fi.write(reinterpret_cast<const char*>(chunks[t].idx.data()), chunks[t].idx.size() * sizeof(uint16_t));
            fv.write(reinterpret_cast<const char*>(chunks[t].val.data()), chunks[t].val.size() * sizeof(int8_t));
        }
    }
    Threads.set(0);
    return 0;
}
