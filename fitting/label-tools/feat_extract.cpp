// feat_extract.cpp — Fast C++ interpretable chess feature bank (128 features) for SF19 distillation.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "types.h"

using namespace Stockfish;

static constexpr int NFEATS = 128;

static std::vector<std::string> read_fens(const std::string& path) {
    std::ifstream ifs(path);
    std::vector<std::string> fens;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab != std::string::npos) {
            std::string c0 = line.substr(0, tab);
            if (c0.find('/') != std::string::npos) line = c0;
            else {
                auto tab2 = line.find('\t', tab + 1);
                line = line.substr(tab + 1, tab2 == std::string::npos ? std::string::npos : tab2 - tab - 1);
            }
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) fens.push_back(line);
    }
    return fens;
}

static inline Bitboard adj_files_bb(Square s) {
    Bitboard f = file_bb(s);
    return shift(f, EAST) | shift(f, WEST);
}

static inline Bitboard pawn_attacks_all(Color c, Bitboard pawns) {
    return c == WHITE ? (shift(pawns, NORTH_EAST) | shift(pawns, NORTH_WEST))
                      : (shift(pawns, SOUTH_EAST) | shift(pawns, SOUTH_WEST));
}

static inline Bitboard pawn_push_1(Color c, Bitboard pawns, Bitboard empty) {
    return (c == WHITE ? shift(pawns, NORTH) : shift(pawns, SOUTH)) & empty;
}

static inline int rel_rank_of(Color c, Square s) {
    return c == WHITE ? rank_of(s) : (7 - rank_of(s));
}

static inline Bitboard forward_file_bb(Color c, Square s) {
    Bitboard f = file_bb(s);
    int r = rank_of(s);
    Bitboard mask = 0;
    if (c == WHITE) {
        for (int rr = r + 1; rr < 8; ++rr) mask |= rank_bb(Rank(rr));
    } else {
        for (int rr = r - 1; rr >= 0; --rr) mask |= rank_bb(Rank(rr));
    }
    return f & mask;
}

static inline Bitboard passed_span_bb(Color c, Square s) {
    Bitboard f = file_bb(s) | adj_files_bb(s);
    int r = rank_of(s);
    Bitboard mask = 0;
    if (c == WHITE) {
        for (int rr = r + 1; rr < 8; ++rr) mask |= rank_bb(Rank(rr));
    } else {
        for (int rr = r - 1; rr >= 0; --rr) mask |= rank_bb(Rank(rr));
    }
    return f & mask;
}

static inline int cheb_dist(Square a, Square b) {
    return std::max(std::abs(int(file_of(a)) - int(file_of(b))),
                    std::abs(int(rank_of(a)) - int(rank_of(b))));
}

static void extract_one(const Position& pos, float* out) {
    std::memset(out, 0, sizeof(float) * NFEATS);
    const Color us = pos.side_to_move();
    const Color them = ~us;
    const Bitboard occ = pos.pieces();
    const Bitboard empty = ~occ;

    // Basic material & phase
    int n_p[2], n_n[2], n_b[2], n_r[2], n_q[2];
    for (int s = 0; s < 2; ++s) {
        Color c = (s == 0 ? us : them);
        n_p[s] = pos.count<PAWN>(c);
        n_n[s] = pos.count<KNIGHT>(c);
        n_b[s] = pos.count<BISHOP>(c);
        n_r[s] = pos.count<ROOK>(c);
        n_q[s] = pos.count<QUEEN>(c);
    }
    int units = (n_n[0]+n_n[1]) + (n_b[0]+n_b[1]) + 2*(n_r[0]+n_r[1]) + 4*(n_q[0]+n_q[1]);
    float mg = std::min(units, 24) / 24.0f;
    float eg = 1.0f - mg;
    int simple_mat = 208*(n_p[0]-n_p[1]) + 781*(n_n[0]-n_n[1]) + 825*(n_b[0]-n_b[1])
                   + 1276*(n_r[0]-n_r[1]) + 2538*(n_q[0]-n_q[1]);
    int npm_diff = 781*(n_n[0]-n_n[1]) + 825*(n_b[0]-n_b[1]) + 1276*(n_r[0]-n_r[1]) + 2538*(n_q[0]-n_q[1]);
    int queens_tot = n_q[0] + n_q[1];
    int total_pcs = pos.count<ALL_PIECES>();
    int total_pawns = n_p[0] + n_p[1];

    out[0] = mg;
    out[1] = float(simple_mat);
    out[2] = float(std::abs(simple_mat));
    out[3] = float(units);
    out[4] = float(queens_tot);
    out[5] = float(total_pawns);
    out[6] = float(n_p[0] - n_p[1]);
    out[7] = float(npm_diff);

    // Precompute attack bitboards by piece type for both sides
    Bitboard att_by[2][PIECE_TYPE_NB] = {};
    Bitboard att_all[2] = {};
    Bitboard att_by2[2] = {};
    int mob_cnt[2] = {0, 0};

    for (int s = 0; s < 2; ++s) {
        Color c = (s == 0 ? us : them);
        att_by[s][PAWN] = pawn_attacks_all(c, pos.pieces(c, PAWN));
        att_by[s][KING] = Attacks::attacks_bb<KING>(pos.square<KING>(c));
        att_all[s] = att_by[s][PAWN] | att_by[s][KING];
        att_by2[s] = att_by[s][PAWN] & att_by[s][KING];
        // Double pawn attacks
        Bitboard p1 = (c == WHITE) ? shift(pos.pieces(c, PAWN), NORTH_EAST) : shift(pos.pieces(c, PAWN), SOUTH_EAST);
        Bitboard p2 = (c == WHITE) ? shift(pos.pieces(c, PAWN), NORTH_WEST) : shift(pos.pieces(c, PAWN), SOUTH_WEST);
        att_by2[s] |= (p1 & p2);

        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            Bitboard bb = pos.pieces(c, pt);
            while (bb) {
                Square sq = pop_lsb(bb);
                Bitboard a = Attacks::attacks_bb(pt, sq, occ);
                att_by2[s] |= (att_all[s] & a);
                att_by[s][pt] |= a;
                att_all[s] |= a;
                mob_cnt[s] += popcount(a & ~pos.pieces(c));
            }
        }
    }

    // === BLOCK A: FullThreats-inspired Attacks & Defenses (indices 8..47) ===
    // Track per side s in {0=us, 1=them}:
    float p_att_minor[2]={}, p_att_major[2]={}, p_att_safe_pc[2]={}, p_att_unsafe_pc[2]={};
    float minor_att_high[2]={}, rook_att_q[2]={}, q_att_r[2]={}, q_att_b[2]={}, b_att_p[2]={};
    float p_def_n[2]={}, p_def_b[2]={}, p_def_r[2]={}, n_def_p[2]={}, b_def_p[2]={}, n_def_n[2]={}, r_def_r[2]={}, q_def_pr[2]={};
    float hang_pc[2]={}, loose_minor[2]={}, loose_rook[2]={}, cheaper_att[2]={}, push_threat[2]={};
    float multi_att_opp[2]={}, pinned_opp[2]={};

    constexpr int PV[PIECE_TYPE_NB] = {0, 1, 3, 3, 5, 9, 100, 0};

    for (int s = 0; s < 2; ++s) {
        Color c = (s == 0 ? us : them);
        Color o = ~c;
        int os = 1 - s;
        Bitboard opp_non_pk = pos.pieces(o) & ~pos.pieces(o, PAWN) & ~pos.pieces(o, KING);
        Bitboard own_pawns = pos.pieces(c, PAWN);
        Bitboard safe_pawns = own_pawns & (~att_all[os] | att_all[s]);
        Bitboard safe_p_att = pawn_attacks_all(c, safe_pawns);
        Bitboard all_p_att = att_by[s][PAWN];
        Bitboard unsafe_p_att = all_p_att & ~safe_p_att;

        p_att_minor[s] = popcount(all_p_att & (pos.pieces(o, KNIGHT) | pos.pieces(o, BISHOP)));
        p_att_major[s] = popcount(all_p_att & (pos.pieces(o, ROOK) | pos.pieces(o, QUEEN)));
        p_att_safe_pc[s] = popcount(safe_p_att & opp_non_pk);
        p_att_unsafe_pc[s] = popcount(unsafe_p_att & opp_non_pk);

        minor_att_high[s] = popcount((att_by[s][KNIGHT] | att_by[s][BISHOP]) & (pos.pieces(o, ROOK) | pos.pieces(o, QUEEN)))
                          + 0.5f * popcount(att_by[s][KNIGHT] & pos.pieces(o, BISHOP));
        rook_att_q[s] = popcount(att_by[s][ROOK] & pos.pieces(o, QUEEN));
        q_att_r[s] = popcount(att_by[s][QUEEN] & pos.pieces(o, ROOK));
        q_att_b[s] = popcount(att_by[s][QUEEN] & pos.pieces(o, BISHOP));
        b_att_p[s] = popcount(att_by[s][BISHOP] & pos.pieces(o, PAWN));

        // Friendly defenses (straight from SF19 FullThreats!)
        p_def_n[s] = popcount(all_p_att & pos.pieces(c, KNIGHT));
        p_def_b[s] = popcount(all_p_att & pos.pieces(c, BISHOP));
        p_def_r[s] = popcount(all_p_att & pos.pieces(c, ROOK));
        n_def_p[s] = popcount(att_by[s][KNIGHT] & pos.pieces(c, PAWN));
        b_def_p[s] = popcount(att_by[s][BISHOP] & pos.pieces(c, PAWN));
        n_def_n[s] = popcount(att_by[s][KNIGHT] & pos.pieces(c, KNIGHT));
        r_def_r[s] = popcount(att_by[s][ROOK] & pos.pieces(c, ROOK));
        q_def_pr[s] = popcount(att_by[s][QUEEN] & (pos.pieces(c, PAWN) | pos.pieces(c, ROOK)));

        // Safe 1-square pawn push threats
        Bitboard push1 = pawn_push_1(c, own_pawns, empty);
        Bitboard safe_push = push1 & ~att_by[os][PAWN] & (~att_all[os] | att_all[s]);
        push_threat[s] = popcount(pawn_attacks_all(c, safe_push) & opp_non_pk);

        // Hanging, loose, cheaper-attacked, multi-attacked, pinned
        Bitboard opp_pinned = pos.blockers_for_king(o) & pos.pieces(o);
        pinned_opp[s] = popcount(opp_pinned & att_all[s]);
        loose_minor[s] = popcount((pos.pieces(o, KNIGHT) | pos.pieces(o, BISHOP)) & ~att_all[os]);
        loose_rook[s] = popcount(pos.pieces(o, ROOK) & ~att_all[os]);

        Bitboard b = pos.pieces(o) & ~pos.pieces(o, KING);
        while (b) {
            Square sq = pop_lsb(b);
            if (!(att_all[s] & sq)) continue;
            PieceType pt = type_of(pos.piece_on(sq));
            bool def = (att_all[os] & sq) != 0;
            if (!def) hang_pc[s] += (pt == PAWN ? 0.4f : 1.0f);
            if ((att_by2[s] & sq) && !(att_by2[os] & sq)) multi_att_opp[s] += (pt == PAWN ? 0.3f : 1.0f);
            int ch = 100;
            if (att_by[s][PAWN] & sq) ch = 1;
            else if ((att_by[s][KNIGHT] | att_by[s][BISHOP]) & sq) ch = 3;
            else if (att_by[s][ROOK] & sq) ch = 5;
            else if (att_by[s][QUEEN] & sq) ch = 9;
            if (ch < PV[pt]) cheaper_att[s] += 1.0f;
        }
    }

    // Store symmetric (us - them) and STM-only / sum versions
    out[8]  = p_att_minor[0] - p_att_minor[1];
    out[9]  = p_att_major[0] - p_att_major[1];
    out[10] = p_att_safe_pc[0] - p_att_safe_pc[1];
    out[11] = p_att_unsafe_pc[0] - p_att_unsafe_pc[1];
    out[12] = minor_att_high[0] - minor_att_high[1];
    out[13] = rook_att_q[0] - rook_att_q[1];
    out[14] = q_att_r[0] - q_att_r[1];
    out[15] = q_att_b[0] - q_att_b[1];
    out[16] = b_att_p[0] - b_att_p[1];
    out[17] = p_def_n[0] - p_def_n[1];
    out[18] = p_def_b[0] - p_def_b[1];
    out[19] = p_def_r[0] - p_def_r[1];
    out[20] = n_def_p[0] - n_def_p[1];
    out[21] = b_def_p[0] - b_def_p[1];
    out[22] = n_def_n[0] - n_def_n[1];
    out[23] = r_def_r[0] - r_def_r[1];
    out[24] = q_def_pr[0] - q_def_pr[1];
    out[25] = hang_pc[0] - hang_pc[1];
    out[26] = loose_minor[0] - loose_minor[1];
    out[27] = loose_rook[0] - loose_rook[1];
    out[28] = cheaper_att[0] - cheaper_att[1];
    out[29] = push_threat[0] - push_threat[1];
    out[30] = multi_att_opp[0] - multi_att_opp[1];
    out[31] = pinned_opp[0] - pinned_opp[1];

    // STM-asymmetric threat features (sum or STM-only — zero mean after flipping? No, positive for STM!)
    out[32] = p_att_safe_pc[0] + p_att_unsafe_pc[0];
    out[33] = p_att_safe_pc[1] + p_att_unsafe_pc[1];
    out[34] = cheaper_att[0];
    out[35] = cheaper_att[1];
    out[36] = hang_pc[0];
    out[37] = hang_pc[1];
    out[38] = push_threat[0];
    out[39] = push_threat[1];
    out[40] = multi_att_opp[0];
    out[41] = multi_att_opp[1];
    out[42] = loose_minor[0] + loose_rook[0];
    out[43] = loose_minor[1] + loose_rook[1];
    out[44] = float(mob_cnt[0] - mob_cnt[1]);
    out[45] = float(mob_cnt[0] + mob_cnt[1]);

    // === BLOCK B: PP_3Wide Pawn-Pair & Pawn-Structure Features (indices 46..75) ===
    float phalanx[2]={}, phalanx_adv[2]={}, chain[2]={}, chain_adv[2]={}, doubled_adj[2]={}, doubled_gap[2]={};
    float isolated[2]={}, islands[2]={}, rammed_adv[2]={}, levers[2]={}, passer_score[2]={}, passer_adv[2]={};
    float passer_free[2]={}, passer_supp[2]={}, passer_race[2]={}, rook_behind_own_p[2]={}, rook_behind_opp_p[2]={};
    float pawn_span[2]={}, pawns_on_bcol[2]={}, shield_intact[2]={}, storm_adv[2]={};

    Bitboard wp = pos.pieces(us, PAWN), bp = pos.pieces(them, PAWN);
    // Pawn levers (shared tension: our pawns attacking their pawns)
    int n_levers = popcount(att_by[0][PAWN] & bp);
    int n_rammed = popcount((us == WHITE ? shift(wp, NORTH) : shift(wp, SOUTH)) & bp);

    for (int s = 0; s < 2; ++s) {
        Color c = (s == 0 ? us : them);
        Color o = ~c;
        Bitboard myp = pos.pieces(c, PAWN);
        Bitboard oppp = pos.pieces(o, PAWN);
        // Phalanx: pairs on same rank, adjacent files (count each pair once via EAST shift)
        Bitboard ph = myp & shift(myp, EAST);
        phalanx[s] = popcount(ph);
        // Advanced phalanx (rank >= 4, 0-indexed >= 3)
        Bitboard ph_b = ph;
        while (ph_b) {
            Square sq = pop_lsb(ph_b);
            if (rel_rank_of(c, sq) >= 3) phalanx_adv[s] += (rel_rank_of(c, sq) >= 4 ? 2.0f : 1.0f);
        }
        // Chains: my pawns defended by my pawns
        Bitboard ch = myp & att_by[s][PAWN];
        chain[s] = popcount(ch);
        Bitboard ch_b = ch;
        while (ch_b) {
            Square sq = pop_lsb(ch_b);
            if (rel_rank_of(c, sq) >= 3) chain_adv[s] += (rel_rank_of(c, sq) >= 4 ? 2.0f : 1.0f);
        }
        // Doubled adjacent vs gapped
        Bitboard fwd1 = (c == WHITE) ? shift(myp, NORTH) : shift(myp, SOUTH);
        doubled_adj[s] = popcount(myp & fwd1);
        Bitboard fwd2 = (c == WHITE) ? shift(fwd1, NORTH) : shift(fwd1, SOUTH);
        doubled_gap[s] = popcount(myp & fwd2);

        // File occupancy, islands, span
        int fmask = 0, fmin = 8, fmax = -1;
        for (int f = 0; f < 8; ++f) {
            if (myp & file_bb(File(f))) {
                fmask |= (1 << f);
                fmin = std::min(fmin, f);
                fmax = std::max(fmax, f);
            }
        }
        if (fmax >= fmin) pawn_span[s] = float(fmax - fmin);
        int isl = 0, prev = 0;
        for (int f = 0; f < 8; ++f) {
            int cur = (fmask >> f) & 1;
            if (cur && !prev) isl++;
            prev = cur;
        }
        islands[s] = float(isl);

        // Per-pawn features: isolated, rammed wedge, passers
        Square my_ksq = pos.square<KING>(c), opp_ksq = pos.square<KING>(o);
        Bitboard pb = myp;
        while (pb) {
            Square sq = pop_lsb(pb);
            int rr = rel_rank_of(c, sq);
            if (!(myp & adj_files_bb(sq))) isolated[s] += 1.0f;
            Square front = (c == WHITE) ? Square(sq + 8) : Square(sq - 8);
            if (oppp & front) {
                if (rr >= 3) rammed_adv[s] += (rr - 2.0f);
            }
            // Passed pawn?
            if (!(oppp & passed_span_bb(c, sq)) && !(myp & forward_file_bb(c, sq))) {
                static constexpr float RWT[8] = {0, 0.2f, 0.4f, 0.8f, 1.6f, 3.2f, 5.5f, 0};
                passer_score[s] += RWT[rr];
                if (rr >= 4) passer_adv[s] += float(rr - 3);
                bool blocked = (occ & front) != 0;
                bool clear_att = (att_all[1-s] & front) == 0;
                if (!blocked && clear_att && rr >= 3) passer_free[s] += RWT[rr];
                if ((att_by[s][PAWN] & sq) || (myp & adj_files_bb(sq) & rank_bb(sq)))
                    passer_supp[s] += RWT[rr];
                // Unstoppable / race metric (weighted by king distance)
                int promo_dist = 7 - rr;
                int opp_kd = cheb_dist(opp_ksq, make_square(file_of(sq), c == WHITE ? RANK_8 : RANK_1));
                if (rr >= 4 && !blocked) {
                    passer_race[s] += RWT[rr] * (opp_kd > promo_dist ? 2.0f : 0.5f);
                }
                // Rook behind passer (Tarrasch)
                Bitboard behind = forward_file_bb(o, sq);
                if (pos.pieces(c, ROOK) & behind) rook_behind_own_p[s] += RWT[rr];
                if (pos.pieces(o, ROOK) & behind) rook_behind_opp_p[s] += RWT[rr];
            }
        }

        // Bad bishop: own pawns on same square color as own single bishop
        if (n_b[s] == 1) {
            Square bsq = lsb(pos.pieces(c, BISHOP));
            bool light = ((file_of(bsq) + rank_of(bsq)) & 1) != 0;
            constexpr Bitboard DARK_SQ = 0xAA55AA55AA55AA55ULL;
            Bitboard col_mask = light ? ~DARK_SQ : DARK_SQ;
            pawns_on_bcol[s] = popcount(myp & col_mask);
        }

        // King shelter intactness (pawns in front of king)
        int kf = std::clamp(int(file_of(my_ksq)), 1, 6);
        int kr = rel_rank_of(c, my_ksq);
        if (kr <= 1) {
            for (int f = kf - 1; f <= kf + 1; ++f) {
                Square s2 = make_square(File(f), c == WHITE ? RANK_2 : RANK_7);
                Square s3 = make_square(File(f), c == WHITE ? RANK_3 : RANK_6);
                if (myp & s2) shield_intact[s] += 1.0f;
                else if (myp & s3) shield_intact[s] += 0.5f;
            }
        }
        // Enemy king pawn storm
        int okf = std::clamp(int(file_of(opp_ksq)), 1, 6);
        for (int f = okf - 1; f <= okf + 1; ++f) {
            Bitboard fp = myp & file_bb(File(f));
            while (fp) {
                int rr = rel_rank_of(c, pop_lsb(fp));
                if (rr >= 3) storm_adv[s] += float(rr - 2);
            }
        }
    }

    out[46] = phalanx[0] - phalanx[1];
    out[47] = phalanx_adv[0] - phalanx_adv[1];
    out[48] = chain[0] - chain[1];
    out[49] = chain_adv[0] - chain_adv[1];
    out[50] = doubled_adj[0] - doubled_adj[1];
    out[51] = doubled_gap[0] - doubled_gap[1];
    out[52] = isolated[0] - isolated[1];
    out[53] = islands[0] - islands[1];
    out[54] = rammed_adv[0] - rammed_adv[1];
    out[55] = float(n_levers);
    out[56] = float(n_rammed);
    out[57] = passer_score[0] - passer_score[1];
    out[58] = passer_adv[0] - passer_adv[1];
    out[59] = passer_free[0] - passer_free[1];
    out[60] = passer_supp[0] - passer_supp[1];
    out[61] = passer_race[0]; // STM passer race!
    out[62] = passer_race[1]; // NSTM passer race!
    out[63] = rook_behind_own_p[0] - rook_behind_own_p[1];
    out[64] = rook_behind_opp_p[0] - rook_behind_opp_p[1];
    out[65] = pawn_span[0] - pawn_span[1];
    out[66] = pawn_span[0] + pawn_span[1];
    out[67] = pawns_on_bcol[0] - pawns_on_bcol[1];
    out[68] = shield_intact[0] - shield_intact[1];
    out[69] = storm_adv[0] - storm_adv[1];

    // === BLOCK C: King-Relative Geometry & King Safety (indices 70..95) ===
    Square ks[2] = {pos.square<KING>(us), pos.square<KING>(them)};
    int kf0 = file_of(ks[0]), kf1 = file_of(ks[1]);
    bool opp_wings = ((kf0 <= 2 && kf1 >= 5) || (kf0 >= 5 && kf1 <= 2));
    bool ks_center[2] = {kf0 >= 3 && kf0 <= 4 && rel_rank_of(us, ks[0]) <= 1,
                         kf1 >= 3 && kf1 <= 4 && rel_rank_of(them, ks[1]) <= 1};

    float kz_att[2]={}, kz_heavy[2]={}, pcs_near_opp_k[2]={}, pcs_near_own_k[2]={};
    float open_files_near_k[2]={}, semi_files_near_k[2]={}, rook_open[2]={}, rook_7th[2]={};
    float king_cent[2]={}, king_pawn_prox[2]={};
    Bitboard all_pawns = pos.pieces(PAWN);

    for (int s = 0; s < 2; ++s) {
        Color c = (s == 0 ? us : them);
        Color o = ~c;
        int os = 1 - s;
        Square myk = ks[s], oppk = ks[os];
        Bitboard ok_ring = Attacks::attacks_bb<KING>(oppk) | oppk;
        kz_att[s] = popcount(ok_ring & att_all[s]);
        kz_heavy[s] = popcount(ok_ring & (att_by[s][QUEEN] | att_by[s][ROOK]));

        // Piece proximity to enemy king and own king
        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            float wt = (pt == QUEEN ? 2.0f : (pt == ROOK ? 1.2f : 1.0f));
            Bitboard bb = pos.pieces(c, pt);
            while (bb) {
                Square sq = pop_lsb(bb);
                int d_opp = cheb_dist(sq, oppk);
                int d_own = cheb_dist(sq, myk);
                pcs_near_opp_k[s] += wt * std::max(0, 5 - d_opp);
                pcs_near_own_k[s] += wt * std::max(0, 4 - d_own);
            }
        }
        // Open / semi-open files near MY king (vulnerability!)
        int kf = std::clamp(int(file_of(myk)), 1, 6);
        for (int f = kf - 1; f <= kf + 1; ++f) {
            Bitboard fb = file_bb(File(f));
            if (!(all_pawns & fb)) open_files_near_k[s] += 1.0f;
            else if (!(pos.pieces(c, PAWN) & fb)) semi_files_near_k[s] += 1.0f;
        }
        // Rook on open file / 7th rank
        Bitboard rb = pos.pieces(c, ROOK);
        while (rb) {
            Square sq = pop_lsb(rb);
            if (!(all_pawns & file_bb(sq))) rook_open[s] += 1.0f;
            if (rel_rank_of(c, sq) == 6) rook_7th[s] += 1.0f;
        }
        // King centralization (endgame activity)
        float df_c = std::abs(int(file_of(myk)) - 3.5f);
        float dr_c = std::abs(int(rank_of(myk)) - 3.5f);
        king_cent[s] = 7.0f - (df_c + dr_c);
        // King proximity to enemy pawns
        if (pos.pieces(o, PAWN)) {
            int best_d = 7;
            Bitboard ep = pos.pieces(o, PAWN);
            while (ep) best_d = std::min(best_d, cheb_dist(myk, pop_lsb(ep)));
            king_pawn_prox[s] = float(7 - best_d);
        }
    }

    out[70] = opp_wings ? 1.0f : 0.0f;
    out[71] = opp_wings ? (storm_adv[0] - storm_adv[1]) : 0.0f;
    out[72] = opp_wings ? (pcs_near_opp_k[0] - pcs_near_opp_k[1]) : 0.0f;
    out[73] = (ks_center[0] ? 1.0f : 0.0f) - (ks_center[1] ? 1.0f : 0.0f);
    out[74] = (queens_tot > 0 ? out[73] : 0.0f);
    out[75] = kz_att[0] - kz_att[1];
    out[76] = kz_att[0] + kz_att[1];
    out[77] = kz_heavy[0] - kz_heavy[1];
    out[78] = kz_heavy[0] + kz_heavy[1];
    out[79] = pcs_near_opp_k[0] - pcs_near_opp_k[1];
    out[80] = pcs_near_own_k[0] - pcs_near_own_k[1];
    out[81] = open_files_near_k[1] - open_files_near_k[0]; // positive = opp king more open
    out[82] = open_files_near_k[0] + open_files_near_k[1];
    out[83] = semi_files_near_k[1] - semi_files_near_k[0];
    out[84] = semi_files_near_k[0] + semi_files_near_k[1];
    out[85] = rook_open[0] - rook_open[1];
    out[86] = rook_7th[0] - rook_7th[1];
    out[87] = king_cent[0] - king_cent[1];
    out[88] = king_pawn_prox[0] - king_pawn_prox[1];
    // K+P opposition indicator
    bool pure_kp = (units == 0);
    int kdf = std::abs(int(file_of(ks[0])) - int(file_of(ks[1])));
    int kdr = std::abs(int(rank_of(ks[0])) - int(rank_of(ks[1])));
    bool opp_kp = pure_kp && ((kdf == 0 && kdr == 2) || (kdf == 2 && kdr == 0) || (kdf == 2 && kdr == 2));
    out[89] = opp_kp ? 1.0f : 0.0f;

    // === BLOCK D: Material Imbalance, Simplification & Endgame Conversion (indices 90..127) ===
    // 1. Simplification: material lead x (24 - units)
    float lead_pawns = std::clamp(simple_mat / 208.0f, -6.0f, 6.0f);
    float lead_tanh = std::tanh(simple_mat / 450.0f);
    int leader = (simple_mat > 0) ? 0 : (simple_mat < 0 ? 1 : -1);
    int leader_pawns = (leader >= 0) ? n_p[leader] : std::min(n_p[0], n_p[1]);
    int opp_pcs_of_leader = (leader >= 0) ? (n_n[1-leader] + n_b[1-leader] + 2*n_r[1-leader] + 4*n_q[1-leader]) : 0;

    out[90] = lead_pawns * eg;                              // linear simplification
    out[91] = (queens_tot == 0) ? (lead_pawns * eg) : 0.0f; // Queens-off simplification!
    out[92] = (queens_tot == 0 && leader_pawns > 0) ? (lead_pawns * eg) : 0.0f;
    out[93] = (queens_tot == 0 && leader_pawns > 0) ? (lead_tanh * eg) : 0.0f;
    out[94] = (leader_pawns == 0 && simple_mat != 0) ? lead_pawns : 0.0f; // leader has 0 pawns!
    out[95] = (leader_pawns == 1 && simple_mat != 0 && units > 0) ? lead_pawns : 0.0f; // leader has 1 pawn!
    out[96] = (leader >= 0 && leader_pawns > 0) ? (std::copysign(1.0f, float(simple_mat)) * (12 - std::min(opp_pcs_of_leader, 12))) : 0.0f;

    // 2. Bishop pair, Bishop vs Knight, OCB, Exchanges, Q-imbalances
    float bpair = float((n_b[0] >= 2) - (n_b[1] >= 2));
    float b_minus_n = float((n_b[0] - n_n[0]) - (n_b[1] - n_n[1]));
    bool ocb = (n_b[0] == 1 && n_b[1] == 1) &&
               (((file_of(lsb(pos.pieces(us, BISHOP))) + rank_of(lsb(pos.pieces(us, BISHOP)))) & 1) !=
                ((file_of(lsb(pos.pieces(them, BISHOP))) + rank_of(lsb(pos.pieces(them, BISHOP)))) & 1));
    int open_files = 0;
    for (int f = 0; f < 8; ++f) if (!(all_pawns & file_bb(File(f)))) open_files++;
    bool pawns_both_wings = ((all_pawns & (FileABB|FileBBB|FileCBB)) != 0) && ((all_pawns & (FileFBB|FileGBB|FileHBB)) != 0);

    out[97]  = bpair;
    out[98]  = bpair * float(open_files);
    out[99]  = bpair * float(16 - total_pawns);
    out[100] = b_minus_n;
    out[101] = b_minus_n * float(n_rammed); // B vs N in locked center
    out[102] = b_minus_n * (pawns_both_wings ? 1.0f : -1.0f);
    out[103] = b_minus_n * (queens_tot > 0 ? 1.0f : 0.0f); // Q+B vs Q+N!
    out[104] = b_minus_n * (queens_tot == 0 && (n_r[0]+n_r[1]) > 0 ? 1.0f : 0.0f); // R+B vs R+N!
    out[105] = (ocb && queens_tot > 0) ? (kz_att[0] - kz_att[1]) : 0.0f; // OCB + Queens attacking!
    out[106] = (ocb && queens_tot == 0 && (n_r[0]+n_r[1]) > 0) ? lead_pawns : 0.0f; // OCB + Rooks!
    out[107] = (ocb && units == 2) ? lead_pawns : 0.0f; // Pure OCB!

    // Exchange & Major imbalances
    int exch = (n_r[0] - n_r[1]);
    int min_d = (n_n[0] + n_b[0]) - (n_n[1] + n_b[1]);
    bool is_exch = (n_q[0] == n_q[1]) && (exch * min_d < 0) && (std::abs(exch) == 1 && std::abs(min_d) == 1);
    bool is_2m_vs_r = (n_q[0] == n_q[1]) && (exch * min_d < 0) && (std::abs(exch) == 1 && std::abs(min_d) == 2);
    out[108] = is_exch ? float(exch) : 0.0f;
    out[109] = (is_exch && queens_tot > 0) ? float(exch) : 0.0f;
    out[110] = (is_exch && queens_tot == 0) ? float(exch) : 0.0f;
    out[111] = is_2m_vs_r ? float(min_d > 0 ? 1 : -1) : 0.0f;
    out[112] = is_2m_vs_r ? float((min_d > 0 ? 1 : -1) * open_files) : 0.0f;
    out[113] = (n_q[0] != n_q[1]) ? float(n_q[0] - n_q[1]) : 0.0f;
    out[114] = (pawns_both_wings && units > 0 && queens_tot == 0) ? lead_pawns : 0.0f;
    out[115] = (!pawns_both_wings && units > 0 && queens_tot == 0) ? lead_pawns : 0.0f;

    // Rook endgame specific
    bool is_rook_eg = (queens_tot == 0 && n_n[0]==0 && n_n[1]==0 && n_b[0]==0 && n_b[1]==0 && n_r[0]==1 && n_r[1]==1);
    out[116] = is_rook_eg ? lead_pawns : 0.0f;
    out[117] = (is_rook_eg && !pawns_both_wings) ? lead_pawns : 0.0f;
    out[118] = (is_rook_eg && pawns_both_wings) ? lead_pawns : 0.0f;

    // Queen endgame specific
    bool is_queen_eg = (n_q[0]==1 && n_q[1]==1 && n_n[0]==0 && n_n[1]==0 && n_b[0]==0 && n_b[1]==0);
    out[119] = is_queen_eg ? lead_pawns : 0.0f;

    // Space / central control (squares on ranks 3-5 files c-f controlled by our pawns/pieces)
    Bitboard center_us = (us == WHITE) ? ((FileCBB|FileDBB|FileEBB|FileFBB) & (Rank3BB|Rank4BB|Rank5BB))
                                       : ((FileCBB|FileDBB|FileEBB|FileFBB) & (Rank4BB|Rank5BB|Rank6BB));
    Bitboard center_th = (them == WHITE) ? ((FileCBB|FileDBB|FileEBB|FileFBB) & (Rank3BB|Rank4BB|Rank5BB))
                                         : ((FileCBB|FileDBB|FileEBB|FileFBB) & (Rank4BB|Rank5BB|Rank6BB));
    out[120] = float(popcount(att_all[0] & center_us) - popcount(att_all[1] & center_th));
    out[121] = float(popcount(att_by[0][PAWN] & center_us) - popcount(att_by[1][PAWN] & center_th));

    // Weak squares / outpost holes (squares in enemy half attacked by our pawns, not attackable by enemy pawns)
    Bitboard opp_half_us = (us == WHITE) ? (Rank5BB|Rank6BB) : (Rank3BB|Rank4BB);
    Bitboard opp_half_th = (them == WHITE) ? (Rank5BB|Rank6BB) : (Rank3BB|Rank4BB);
    out[122] = float(popcount(pos.pieces(us, KNIGHT) & opp_half_us & att_by[0][PAWN] & ~att_by[1][PAWN])
                   - popcount(pos.pieces(them, KNIGHT) & opp_half_th & att_by[1][PAWN] & ~att_by[0][PAWN]));

    // Mobility asymmetry (STM activity vs NSTM activity)
    out[123] = float(mob_cnt[0]);
    out[124] = float(mob_cnt[1]);
    // Pure queen/rook activity ratio
    out[125] = float(open_files);
    // Piece count bucket
    out[126] = float((total_pcs - 1) / 4);
    // Check if strictly quiet (no hanging / cheaper captures either side)
    out[127] = (cheaper_att[0] == 0 && cheaper_att[1] == 0 && hang_pc[0] == 0 && hang_pc[1] == 0) ? 1.0f : 0.0f;
}

int main(int argc, char** argv) {
    Attacks::init();
    Position::init();
    if (argc < 3) {
        std::cerr << "Usage: feat_extract <fen_file> <out_f32> [threads=4]\n";
        return 1;
    }
    auto fens = read_fens(argv[1]);
    size_t N = fens.size();
    std::vector<float> out(N * NFEATS, 0.0f);
    int nthreads = argc > 3 ? std::max(1, std::min(std::atoi(argv[3]), 4)) : 4;
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        while (true) {
            size_t start = cursor.fetch_add(256);
            if (start >= N) break;
            size_t end = std::min(N, start + 256);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                if (!pos.checkers()) extract_one(pos, &out[i * NFEATS]);
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    std::ofstream ofs(argv[2], std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
    std::cerr << "Extracted " << NFEATS << " features for " << N << " FENs -> " << argv[2] << "\n";
    return 0;
}
