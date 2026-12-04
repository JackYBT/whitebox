// tools/mech_defs_v2.h — Wave 2 High-Speed Mechanistic Feature Universe for MECH-PUSH-GEMINI.
// Every block is 100% documented from nn-1a298aa575a0.nnue:
//   - 01_deep_mech_dissection.txt (HalfKA SVD/KingRel, PP_3Wide, 8-Bucket PhaseNL, FullThreats Own->Own)
//   - 02_freq_weighted_mech.txt  (Frequency-weighted Ward K10Z/K12Z/K16Z & MG K6Z_OPPQ, L1 Gate 420 BCOL)
//   - 03_fullthreats_structural_rays.txt (Exact distance laws for R->OwnP, R->OppP Tarrasch, B->OwnP)
//   - 04_l1_bilinear_hessian.txt (L1 Pairwise Hessian: df=2 pawn pairs 44% > df=1, df>=3 wing pairs, N/B pawn blockade)
// ZERO net weights copied; ZERO black-box champion or piece-pair tables imported.
#ifndef MECH_DEFS_V2_H_INCLUDED
#define MECH_DEFS_V2_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>

namespace Stockfish::MechV2 {

enum BlockId : int {
    B_BASE_PSQT   = 0,  //  176: Folded Base PSQT (P..Q, zero-mean, 0.00% NPS in PSQT::psq)
    B_PP_SYM      = 1,  //  942: Folded PP_3Wide (df=0,1: 561) + L1-Hessian df=2 (324) + df>=3 (57) (0.00% NPS in Pawns::probe)
    B_PP_KFLANK   = 2,  //  159: Antisymmetric King-Wing vs Far-Wing pawn pairs df=0,1,2 (1 Score in Pawns::probe, 0.00% NPS!)
    B_KING_Q6     = 3,  //  374: KingSqQ6 (192) + KingExpHeavy (40) + Plane10 KingKing (142) (O(1))
    B_CASTLED_W   = 4,  //  304: Zero-cliff Castled-Wing Asymmetry (O(1) incremental)
    B_K10Z        = 5,  // 6080: 10 SF19-Ward King States x 608 (folded in KingNP[2][32][8][64] & KingPawnBase)
    B_K12Z        = 6,  // 7296: 12 SF19-Ward King States x 608 (97.5% MG R2! folded in KingNP & KingPawnBase)
    B_KPAWN_FULL  = 7,  //  336: Full-board King-to-Pawn (286) + 5x5 OppQ (50) (folded in KingPawnBase/OppQ!)
    B_KREL_NP     = 8,  // 1520: Full-board King-to-NonPawn (1320) + 5x5 OppQ delta (200) (folded in KingNP[2][32][8][64]!)
    B_KBOX7_DIST  = 9,  //  840: 7x7 Non-Pawn KingBox (784) + Endgame ChebDist (56) (folded in KingNP[2][32][8][64]!)
    B_PHASE_NL    = 10, //  528: Mutually-exclusive Opening / Queenless-MG / Late-EG PSQT shifts (zero-mean)
    B_FAST_RAYS   = 11, //  116: Zero-magic FullThreats Tarrasch R->P / B->P / P+Outpost / Batteries / BCOL Gate 420 / Blockade
    B_K6Z_OPPQ    = 12, // 3648: 6 SF19-MG-Ward King-Exposure States x 608 active when OppQ==1 (0.00% extra NPS in KingNP[1]!)
    B_K16Z        = 13, // 9728: 16 SF19-Ward MG+EG King States x 608 (0.00% extra NPS in KingNP!)
    B_NB          = 14
};

constexpr int BLK_SIZES[B_NB] = {
    176, 942, 159, 374, 304, 6080, 7296, 336, 1520, 840, 528, 116, 3648, 9728
};

constexpr int BLK_OFFSETS[B_NB] = {
    0,      //  0: BASE_PSQT (176)
    176,    //  1: PP_SYM (942)
    1118,   //  2: PP_KFLANK (159)
    1277,   //  3: KING_Q6 (374)
    1651,   //  4: CASTLED_W (304)
    1955,   //  5: K10Z (6080)
    8035,   //  6: K12Z (7296)
    15331,  //  7: KPAWN_FULL (336)
    15667,  //  8: KREL_NP (1520)
    17187,  //  9: KBOX7_DIST (840)
    18027,  // 10: PHASE_NL (528)
    18555,  // 11: FAST_RAYS (116)
    18671,  // 12: K6Z_OPPQ (3648)
    22319   // 13: K16Z (9728)
};
constexpr int TOTAL_SLOTS = 32047;

inline int base_psqt_slot(int pt0, int sq) {
    if (pt0 == 0) {
        int r = (sq >> 3) - 1;
        return (r >= 0 && r <= 5) ? (r * 8 + (sq & 7)) : -1;
    }
    int r = sq >> 3, f = sq & 7;
    int ef = f < 4 ? f : 7 - f;
    return 48 + (pt0 - 1) * 32 + r * 4 + ef;
}

inline int king_zone_8(int kr, int kf) {
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 2 : 3));
    if (kr == 1) return ef <= 1 ? 1 : 4;
    if (kr <= 3) return ef <= 1 ? 5 : 6;
    return 7;
}

inline int king_zone_10(int kr, int kf) {
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 3 : 4));
    if (kr == 1) return ef == 0 ? 1 : (ef == 1 ? 2 : (ef == 2 ? 5 : 6));
    if (kr == 2) return ef <= 1 ? 5 : 7;
    if (kr <= 4) return 8;
    return 9;
}

// 12 SF19-Ward-discovered natural king states (02_freq_weighted_mech.txt: 97.5% MG / 79.3% EG R2)
inline int king_zone_12(int kr, int kf) {
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 2 : 3)); // g1, h1, f1, e1
    if (kr == 1) return ef == 1 ? 4 : (ef == 0 ? 5 : (ef == 2 ? 6 : 7)); // g2, h2, f2, e2
    if (kr == 2) return ef <= 1 ? 8 : 9;                                 // Wing r3 (g3/h3) vs Center r3 (e3/f3)
    if (kr <= 4) return ef <= 1 ? 8 : 10;                                // Wing r4-5 vs Fighting Center r4-5
    return 11;                                                           // Deep Invading King r6-8
}

// 6 SF19-MG-Ward King-Exposure States for Enemy-Queen-Present Shift (02_freq_weighted_mech.txt lines 44-49!)
//   0: Castled-g1 (45.9% MG, OppQ=+43)
//   1: Corner-Luft h1/g2/h2 (12.3% MG, OppQ=+9)
//   2: Semi-Castled f1 (8.8% MG, OppQ=-24)
//   3: Uncastled-Center e1 (22.0% MG, OppQ=-38)
//   4: Exposed-2nd/Wing-3rd e2/f2/g3/h3 (8.7% MG, OppQ=-68)
//   5: Walked/Open-Board e3/f3/r4-8 (2.3% MG, OppQ=-193)
inline int king_zone_6_oppq(int kr, int kf) {
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 2 : 3));
    if (kr == 1) return ef <= 1 ? 1 : 4;
    if (kr == 2 && ef <= 1) return 4;
    return 5;
}

// 16 SF19-Ward MG+EG King States (adds the 4 natural EG Ward splits from 02_freq_weighted_mech.txt lines 72-79):
//   0..7: g1, h1, f1, e1, g2, h2, f2, e2 (exact back-two-ranks MG states)
//   8: Wing-r3 (g3/h3), 9: SemiCenter-r3 (f3), 10: Center-r3 (e3)
//  11: Wing-Active r4-5 (g4-h5), 12: Center-r4 (e4/f4), 13: Center-r5 (e5/f5)
//  14: Invading-r6 (a6-h6), 15: Deep-Invading-r7-8 (a7-h8)
inline int king_zone_16(int kr, int kf) {
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 2 : 3));
    if (kr == 1) return ef == 1 ? 4 : (ef == 0 ? 5 : (ef == 2 ? 6 : 7));
    if (kr == 2) return ef <= 1 ? 8 : (ef == 2 ? 9 : 10);
    if (kr == 3) return ef <= 1 ? 11 : 12;
    if (kr == 4) return ef <= 1 ? 11 : 13;
    if (kr == 5) return 14;
    return 15;
}

inline int kpsq_slot_608(int is_opp, int pt0, int msq) {
    int base = is_opp * 304;
    if (pt0 == 0) {
        int r = (msq >> 3) - 1;
        return (r >= 0 && r <= 5) ? (base + r * 8 + (msq & 7)) : -1;
    }
    return base + 48 + (pt0 - 1) * 64 + msq;
}

inline int cw_slot_304(int is_opp, int pt0, int r, int ef) {
    int base = is_opp * 152;
    if (pt0 == 0) return (r >= 1 && r <= 6) ? (base + (r - 1) * 4 + ef) : -1;
    return base + 24 + (pt0 - 1) * 32 + r * 4 + ef;
}

inline int tri_lt(int r1, int r2) { return r1 * (11 - r1) / 2 + (r2 - r1 - 1); }
inline int tri_le(int r1, int r2) { return r1 * (13 - r1) / 2 + (r2 - r1); }

// ---------------------------------------------------------------------------
// B1: PP_SYM_FULL (942 compact slots, 0 dead slots!)
//   0..188   : df in {0, 1} Own-Own (60 + 108 + 21 = 189)
//   189..560 : df in {0, 1} Own-Opp (120 + 216 + 36 = 372) -> total df<=1 = 561!
//   561..668 : df == 2 Own-Own (3 folded pairs x 36 = 108)
//   669..884 : df == 2 Own-Opp (3 folded pairs x 2 x 36 = 216) -> total df<=2 = 885!
//   885..905 : df >= 3 Own-Own (21)
//   906..941 : df >= 3 Own-Opp (36) -> total = 942!
// ---------------------------------------------------------------------------
inline int pp_sym_oo_slot(int f1, int r1, int f2, int r2) {
    int df = std::abs(f1 - f2);
    if (df == 0) {
        if (r1 == r2) return -1;
        int lo = r1 < r2 ? r1 : r2, hi = r1 < r2 ? r2 : r1;
        int ef = f1 < 4 ? f1 : 7 - f1;
        return ef * 15 + tri_lt(lo, hi); // 0..59
    }
    if (df == 1) {
        if (f1 > f2) { std::swap(f1, f2); std::swap(r1, r2); }
        if (f1 == 3 && f2 == 4) {
            int lo = r1 <= r2 ? r1 : r2, hi = r1 <= r2 ? r2 : r1;
            return 168 + tri_le(lo, hi); // 168..188
        }
        if (f1 >= 4) { int nf1 = 7 - f2, nf2 = 7 - f1; std::swap(r1, r2); f1 = nf1; f2 = nf2; }
        return 60 + f1 * 36 + r1 * 6 + r2; // 60..167
    }
    if (df == 2) {
        if (f1 > f2) { std::swap(f1, f2); std::swap(r1, r2); }
        if (f1 >= 3) { int nf1 = 7 - f2, nf2 = 7 - f1; std::swap(r1, r2); f1 = nf1; f2 = nf2; }
        return 561 + f1 * 36 + r1 * 6 + r2; // 561..668
    }
    int lo = r1 <= r2 ? r1 : r2, hi = r1 <= r2 ? r2 : r1;
    return 885 + tri_le(lo, hi); // 885..905
}

inline int pp_sym_op_slot(int f_own, int r_own, int f_opp, int r_opp) {
    int df = std::abs(f_own - f_opp);
    if (df == 0) {
        if (r_own == r_opp) return -1;
        int ef = f_own < 4 ? f_own : 7 - f_own;
        return 189 + ef * 30 + r_own * 5 + (r_opp > r_own ? r_opp - 1 : r_opp); // 189..308
    }
    if (df == 1) {
        int flo = f_own < f_opp ? f_own : f_opp, fhi = f_own < f_opp ? f_opp : f_own;
        if (flo == 3 && fhi == 4) return 525 + r_own * 6 + r_opp; // 525..560
        int pair_id, own_is_inner;
        if (flo < 3) { pair_id = flo;     own_is_inner = (f_own == fhi) ? 1 : 0; }
        else         { pair_id = 7 - fhi; own_is_inner = (f_own == flo) ? 1 : 0; }
        return 309 + (pair_id * 2 + own_is_inner) * 36 + r_own * 6 + r_opp; // 309..524
    }
    if (df == 2) {
        int flo = f_own < f_opp ? f_own : f_opp, fhi = f_own < f_opp ? f_opp : f_own;
        int pair_id, own_is_inner;
        if (flo <= 2) { pair_id = flo;     own_is_inner = (f_own == fhi) ? 1 : 0; }
        else          { pair_id = 7 - fhi; own_is_inner = (f_own == flo) ? 1 : 0; }
        return 669 + (pair_id * 2 + own_is_inner) * 36 + r_own * 6 + r_opp; // 669..884
    }
    return 906 + r_own * 6 + r_opp; // 906..941
}

// ---------------------------------------------------------------------------
// B2: PP_KFLANK_ASYM (159 slots = 57 OO + 102 OP, df in {0, 1, 2}!)
//   Pair on queenside wing (max(f1,f2) <= 2): wsign = -1; on kingside wing (min(f1,f2) >= 5): wsign = +1; else 0!
//   Note: df==2 on a wing is strictly (a,c) vs (f,h) — king-shelter fianchetto wing symmetry!
// ---------------------------------------------------------------------------
inline int pp_kflk_wing_sign(int f1, int f2) {
    int mx = f1 > f2 ? f1 : f2, mn = f1 < f2 ? f1 : f2;
    if (mn >= 5) return +1;
    if (mx <= 2) return -1;
    return 0;
}

inline int pp_kflk_oo_slot(int df, int r1, int r2) {
    if (df > 2) return -1;
    int lo = r1 <= r2 ? r1 : r2, hi = r1 <= r2 ? r2 : r1;
    if (df == 0) return (lo == hi) ? -1 : tri_lt(lo, hi); // 0..14
    if (df == 1) return 15 + tri_le(lo, hi);              // 15..35
    return 102 + tri_le(lo, hi);                          // 102..122 (df==2: f+h vs a+c!)
}

inline int pp_kflk_op_slot(int df, int r_own, int r_opp) {
    if (df > 2) return -1;
    if (df == 0) return (r_own == r_opp) ? -1 : (36 + r_own * 5 + (r_opp > r_own ? r_opp - 1 : r_opp)); // 36..65
    if (df == 1) return 66 + r_own * 6 + r_opp;           // 66..101
    return 123 + r_own * 6 + r_opp;                       // 123..158 (df==2)
}

// ---------------------------------------------------------------------------
// B7 (KPAWN_FULL, 336), B8 (KREL_NP, 1520), B9 (KBOX7_DIST, 840)
// ---------------------------------------------------------------------------
inline int kpawn_full_slot(int is_opp, int dx, int dy) {
    if (dx < -3 || dx > 7 || dy < -6 || dy > 6) return -1;
    return is_opp * 143 + (dy + 6) * 11 + (dx + 3);
}
inline int kpawn_5x5q_slot(int is_opp, int dx, int dy) {
    if (dx < -2 || dx > 2 || dy < -1 || dy > 3) return -1;
    return 286 + is_opp * 25 + (dy + 1) * 5 + (dx + 2);
}
inline int krel_np_full_slot(int is_opp, int pt, int dx, int dy) {
    if (dx < -3 || dx > 7 || dy < -7 || dy > 7) return -1;
    int np_idx = is_opp * 4 + (pt - 2);
    return np_idx * 165 + (dy + 7) * 11 + (dx + 3);
}
inline int krel_np_5x5q_slot(int is_opp, int pt, int dx, int dy) {
    if (dx < -2 || dx > 2 || dy < -1 || dy > 3) return -1;
    int np_idx = is_opp * 4 + (pt - 2);
    return 1320 + np_idx * 25 + (dy + 1) * 5 + (dx + 2);
}
inline int kbox7_np_slot(int oppQ, int is_opp, int pt, int dx, int dy) {
    if (dx < -3 || dx > 3 || dy < -2 || dy > 4) return -1;
    int np_idx = is_opp * 4 + (pt - 2);
    return (oppQ * 8 + np_idx) * 49 + (dy + 2) * 7 + (dx + 3);
}
inline int kdist_np_slot(int is_opp, int pt, int cheb) {
    if (cheb < 1 || cheb > 7) return -1;
    return 784 + (is_opp * 4 + (pt - 2)) * 7 + (cheb - 1);
}

inline int king_q6_regime(int ownQ, int oppQ, int units) {
    if (ownQ > 0 && oppQ > 0) return 0;
    if (ownQ == 0 && oppQ > 0) return 1;
    if (ownQ > 0 && oppQ == 0) return 2;
    if (units >= 10) return 3;
    if (units >= 5)  return 4;
    return 5;
}

inline int phase_nl_regime(int totalPcs, int wQ, int bQ, int units) {
    if (totalPcs >= 25 && wQ > 0 && bQ > 0) return 0;
    if (wQ == 0 && bQ == 0 && units >= 6)   return 1;
    if (totalPcs <= 12)                     return 2;
    return -1;
}

} // namespace Stockfish::MechV2
#endif
