// extra_feats.cpp — Fast 32-feature grandmaster tactical/positional principle probe over Classical+Tempo+W2_D4.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "bitboard.h"
#include "position.h"
#include "types.h"

using namespace Stockfish;

static inline Bitboard king_ring(Square ksq) {
    return attacks_bb<KING>(ksq) | square_bb(ksq);
}
static inline Bitboard adj_files(File f) {
    Bitboard b = 0;
    if (f > FILE_A) b |= file_bb(File(f - 1));
    if (f < FILE_H) b |= file_bb(File(f + 1));
    return b;
}
static inline Bitboard fwd_ranks(Color c, Rank r) {
    Bitboard b = 0;
    if (c == WHITE) { for (int rr = r + 1; rr <= RANK_8; ++rr) b |= rank_bb(Rank(rr)); }
    else            { for (int rr = r - 1; rr >= RANK_1; --rr) b |= rank_bb(Rank(rr)); }
    return b;
}
static inline Bitboard p_span(Color c, Square sq) {
    return fwd_ranks(c, rank_of(sq)) & (file_bb(sq) | adj_files(file_of(sq)));
}
static inline Bitboard a_span(Color c, Square sq) {
    return fwd_ranks(c, rank_of(sq)) & adj_files(file_of(sq));
}

static inline void compute_side(const Position& pos, Color c,
                                Bitboard& p_att, Bitboard& n_att, Bitboard& b_att,
                                Bitboard& r_att, Bitboard& q_att, Bitboard& k_att,
                                Bitboard& all_att, Bitboard& by2_att, Bitboard& cheaper_than_min,
                                Bitboard& cheaper_than_maj) {
    const Bitboard occ = pos.pieces();
    const Bitboard pawns = pos.pieces(c, PAWN);
    const Bitboard p1 = (c == WHITE) ? shift<NORTH_WEST>(pawns) : shift<SOUTH_WEST>(pawns);
    const Bitboard p2 = (c == WHITE) ? shift<NORTH_EAST>(pawns) : shift<SOUTH_EAST>(pawns);
    p_att = p1 | p2;
    by2_att = p1 & p2;
    k_att = attacks_bb<KING>(pos.square<KING>(c));
    by2_att |= p_att & k_att;
    all_att = p_att | k_att;
    n_att = b_att = r_att = q_att = 0;
    for (Bitboard bb = pos.pieces(c, KNIGHT); bb;) { Bitboard a = attacks_bb<KNIGHT>(pop_lsb(bb)); by2_att |= all_att & a; n_att |= a; all_att |= a; }
    for (Bitboard bb = pos.pieces(c, BISHOP); bb;) { Bitboard a = attacks_bb<BISHOP>(pop_lsb(bb), occ); by2_att |= all_att & a; b_att |= a; all_att |= a; }
    for (Bitboard bb = pos.pieces(c, ROOK);   bb;) { Bitboard a = attacks_bb<ROOK>(pop_lsb(bb), occ); by2_att |= all_att & a; r_att |= a; all_att |= a; }
    for (Bitboard bb = pos.pieces(c, QUEEN);  bb;) { Bitboard a = attacks_bb<QUEEN>(pop_lsb(bb), occ); by2_att |= all_att & a; q_att |= a; all_att |= a; }
    cheaper_than_min = p_att;
    cheaper_than_maj = p_att | n_att | b_att;
}

static void extract_side(const Position& pos, Color us, float out[32]) {
    const Color them = ~us;
    const Bitboard occ = pos.pieces();
    Bitboard up, un, ub, ur, uq, uk, uall, uby2, ucmin, ucmaj;
    Bitboard tp, tn, tb, tr, tq, tk, tall, tby2, tcmin, tcmaj;
    compute_side(pos, us,   up, un, ub, ur, uq, uk, uall, uby2, ucmin, ucmaj);
    compute_side(pos, them, tp, tn, tb, tr, tq, tk, tall, tby2, tcmin, tcmaj);

    const Bitboard t_pcs = pos.pieces(them, KNIGHT, BISHOP, ROOK, QUEEN);
    const Bitboard t_maj = pos.pieces(them, ROOK, QUEEN);
    const Bitboard t_min = pos.pieces(them, KNIGHT, BISHOP);
    const Bitboard t_pn  = pos.pieces(them, PAWN);
    const Bitboard u_pcs = pos.pieces(us, KNIGHT, BISHOP, ROOK, QUEEN);
    const Bitboard u_occ = pos.pieces(us);
    const Bitboard t_occ = pos.pieces(them);
    const Bitboard t_hang = uall & ~tall & (t_pcs | t_pn);
    const Bitboard t_ov   = uby2 & ~tby2 & (t_pcs | t_pn);
    const Square   tksq   = pos.square<KING>(them);
    const Square   uksq   = pos.square<KING>(us);

    // f0: Pawn fork of >=2 enemy pieces
    int f0 = 0;
    for (Bitboard bb = pos.pieces(us, PAWN); bb;) {
        Square sq = pop_lsb(bb);
        Bitboard a = pawn_attacks_bb(us, sq) & t_pcs;
        if (more_than_one(a)) f0++;
    }
    // f1: Knight fork of >=2 enemy pieces/king (or valuable targets)
    int f1 = 0;
    for (Bitboard bb = pos.pieces(us, KNIGHT); bb;) {
        Square sq = pop_lsb(bb);
        Bitboard a = attacks_bb<KNIGHT>(sq) & (t_maj | square_bb(tksq) | (t_min & ~tall));
        if (more_than_one(a)) f1++;
    }
    // f2: B/R/Q fork of >=2 valuable/undefended targets
    int f2 = 0, f3 = 0;
    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
        for (Bitboard bb = pos.pieces(us, pt); bb;) {
            Square sq = pop_lsb(bb);
            Bitboard a = attacks_bb(pt, sq, occ);
            Bitboard val_t = t_hang | t_ov;
            if (pt == KNIGHT || pt == BISHOP) val_t |= t_maj;
            else if (pt == ROOK) val_t |= pos.pieces(them, QUEEN);
            if (more_than_one(a & val_t)) f3++;
            if (pt != KNIGHT && more_than_one(a & (t_hang | (pt == BISHOP ? t_maj : (pt == ROOK ? pos.pieces(them, QUEEN) : t_hang))))) f2++;
        }
    }

    // f4..f6: Pins on enemy king!
    const Bitboard t_block = pos.blockers_for_king(them);
    const Bitboard t_pinned = t_block & t_pcs;
    int f4 = popcount(t_pinned);
    int f5 = popcount(t_pinned & uall);
    int f6 = popcount(t_pinned & (up | ucmin));
    // f7: X-ray through 1 piece onto enemy Q/R
    int f7 = 0;
    for (Bitboard bb = pos.pieces(us, BISHOP, ROOK, QUEEN); bb;) {
        Square sq = pop_lsb(bb);
        PieceType pt = type_of(pos.piece_on(sq));
        Bitboard direct = attacks_bb(pt, sq, occ);
        Bitboard xray = attacks_bb(pt, sq, occ ^ (direct & occ)) & ~direct;
        f7 += popcount(xray & t_maj);
    }

    // f8..f13: Trapped / restricted enemy pieces & safe mobility!
    int f8 = 0, f9 = 0, f10 = 0, f11 = 0, f12 = 0;
    float f13 = 0.0f;
    // Our safe mobility minus enemy safe mobility (extracted symmetrically!)
    auto calc_mob = [&](Color c, Bitboard opp_p, Bitboard opp_min, Bitboard opp_all, Bitboard own_all,
                        int& zmin, int& l1min, int& trk, int& tqn, int& trap_att) {
        float mob = 0.0f;
        const Bitboard own_occ = pos.pieces(c);
        const Bitboard safe_min = ~own_occ & ~opp_p & ~(opp_all & ~own_all);
        const Bitboard safe_rk  = ~own_occ & ~opp_p & ~opp_min & ~(opp_all & ~own_all);
        const Bitboard safe_qn  = ~own_occ & ~opp_p & ~opp_min & ~(opp_all & ~own_all);
        for (PieceType pt : {KNIGHT, BISHOP}) {
            for (Bitboard bb = pos.pieces(c, pt); bb;) {
                Square sq = pop_lsb(bb);
                int m = popcount(attacks_bb(pt, sq, occ) & safe_min);
                mob += std::sqrt(float(m));
                if (m == 0) { zmin++; if (opp_all & sq) trap_att++; }
                if (m <= 1) l1min++;
            }
        }
        for (Bitboard bb = pos.pieces(c, ROOK); bb;) {
            Square sq = pop_lsb(bb);
            int m = popcount(attacks_bb<ROOK>(sq, occ) & safe_rk);
            mob += 0.8f * std::sqrt(float(m));
            if (m <= 2) { trk++; if (opp_all & sq) trap_att++; }
        }
        for (Bitboard bb = pos.pieces(c, QUEEN); bb;) {
            Square sq = pop_lsb(bb);
            int m = popcount(attacks_bb<QUEEN>(sq, occ) & safe_qn);
            mob += 0.6f * std::sqrt(float(m));
            if (m <= 2) { tqn++; if (opp_all & sq) trap_att++; }
        }
        return mob;
    };
    int dummy1=0, dummy2=0, dummy3=0, dummy4=0, dummy5=0;
    f13 = calc_mob(us, tp, tn|tb, tall, uall, dummy1, dummy2, dummy3, dummy4, dummy5);
    // Compute trapped on THEM (good for us!)
    calc_mob(them, up, un|ub, uall, tall, f8, f9, f10, f11, f12);

    // f14..f19: King safety & king-zone attacks!
    const Bitboard tkr = king_ring(tksq);
    float f14 = 2*popcount(un & tkr) + 2*popcount(ub & tkr) + 3*popcount(ur & tkr) + 5*popcount(uq & tkr);
    int f15 = popcount(tkr & uby2 & ~tby2);
    // Safe check squares on enemy king!
    const Bitboard safe_chk = ~u_occ & ~tall;
    int f16 = popcount(attacks_bb<KNIGHT>(tksq) & un & safe_chk)
            + popcount(attacks_bb<BISHOP>(tksq, occ) & ub & safe_chk)
            + popcount(attacks_bb<ROOK>(tksq, occ) & ur & safe_chk)
            + popcount(attacks_bb<QUEEN>(tksq, occ) & uq & safe_chk);
    // Enemy missing pawn shield directly in front of enemy king (weighted by our queen!)
    int t_kf = file_of(tksq), t_kr = rank_of(tksq);
    int shield_cnt = 0;
    for (int df = -1; df <= 1; ++df) {
        int ff = t_kf + df;
        if (ff < 0 || ff > 7) continue;
        Bitboard fbb = file_bb(File(ff)) & t_pn;
        int r1 = (them == WHITE) ? std::min(7, t_kr + 1) : std::max(0, t_kr - 1);
        int r2 = (them == WHITE) ? std::min(7, t_kr + 2) : std::max(0, t_kr - 2);
        if (fbb & (rank_bb(Rank(r1)) | rank_bb(Rank(r2)))) shield_cnt++;
    }
    float f17 = (3 - shield_cnt) * (pos.count<QUEEN>(us) ? 1.0f : 0.3f);
    // Open/semi-open files near enemy king
    float f18 = 0.0f;
    for (int df = -1; df <= 1; ++df) {
        int ff = t_kf + df;
        if (ff < 0 || ff > 7) continue;
        Bitboard fbb = file_bb(File(ff));
        if (!(fbb & t_pn)) f18 += (!(fbb & pos.pieces(us, PAWN)) ? 1.5f : 1.0f);
    }
    if (!pos.pieces(us, ROOK, QUEEN)) f18 = 0.0f;
    // King tropism of our Q+R+N to enemy king
    float f19 = 0.0f;
    for (Bitboard bb = pos.pieces(us, KNIGHT, ROOK, QUEEN); bb;) {
        Square sq = pop_lsb(bb);
        int dist = std::max(std::abs(file_of(sq) - t_kf), std::abs(rank_of(sq) - t_kr));
        float wt = (type_of(pos.piece_on(sq)) == QUEEN) ? 2.0f : 1.0f;
        f19 += wt * std::max(0, 5 - dist);
    }

    // f20..f25: Pawn push threats & passed pawn dynamics
    const Bitboard push1 = ((us == WHITE) ? shift<NORTH>(pos.pieces(us, PAWN)) : shift<SOUTH>(pos.pieces(us, PAWN))) & ~occ;
    const Bitboard safe_push = push1 & ~tp & (~tall | uall);
    const Bitboard push_att = (us == WHITE) ? pawn_attacks_bb<WHITE>(safe_push) : pawn_attacks_bb<BLACK>(safe_push);
    int f20 = popcount(push_att & t_pcs);

    // Passed pawns
    Bitboard our_passers = 0;
    for (Bitboard bb = pos.pieces(us, PAWN); bb;) {
        Square sq = pop_lsb(bb);
        Bitboard span = p_span(us, sq);
        if (!(span & t_pn)) our_passers |= sq;
    }
    int f21 = 0, f22 = 0, f23 = 0;
    for (Bitboard bb = our_passers; bb;) {
        Square sq = pop_lsb(bb);
        int r = relative_rank(us, sq);
        if (our_passers & adj_files(file_of(sq)) & (rank_bb(sq) | pawn_attacks_bb(them, sq) | pawn_attacks_bb(us, sq))) f21 += r;
        Square front = sq + pawn_push(us);
        if (!(occ & front) && !(tall & front)) f22 += r;
        int dist_tk = std::max(std::abs(file_of(tksq) - file_of(sq)), std::abs(rank_of(tksq) - (us == WHITE ? 7 : 0)));
        int steps = 7 - r;
        if (dist_tk > steps + 1) f23 += r;
    }
    int f24 = popcount(our_passers & (us == WHITE ? (Rank5BB|Rank6BB|Rank7BB) : (Rank4BB|Rank3BB|Rank2BB)));
    // Backward/weak enemy pawns on our semi-open file
    int f25 = 0;
    for (int f = 0; f < 8; ++f) {
        Bitboard fbb = file_bb(File(f));
        if (!(fbb & pos.pieces(us, PAWN)) && (fbb & t_pn)) {
            if (!(adj_files(File(f)) & t_pn)) f25++; // isolated pawn on semi-open file
        }
    }

    // f26..f31: Outposts, Rook on 7th, Batteries, MG hanging, Overworked defender, Discovered check!
    const Bitboard outpost_ranks = (us == WHITE) ? (Rank4BB | Rank5BB | Rank6BB) : (Rank5BB | Rank4BB | Rank3BB);
    int f26 = 0;
    for (Bitboard bb = pos.pieces(us, KNIGHT) & outpost_ranks & up; bb;) {
        Square sq = pop_lsb(bb);
        if (!(a_span(us, sq) & t_pn)) f26++;
    }
    const Bitboard rank7 = (us == WHITE) ? Rank7BB : Rank2BB;
    const Bitboard rank8 = (us == WHITE) ? Rank8BB : Rank1BB;
    int f27 = 0;
    if ((square_bb(tksq) & rank8) || (t_pn & rank7))
        f27 = popcount(pos.pieces(us, ROOK) & rank7);
    int f28 = 0;
    for (int f = 0; f < 8; ++f) {
        Bitboard fbb = file_bb(File(f));
        if (!(fbb & pos.pieces(us, PAWN)) && popcount(fbb & pos.pieces(us, ROOK, QUEEN)) >= 2) f28++;
    }
    // f29: Hanging enemy targets (all phases)
    float f29 = popcount(uall & ~tall & t_pcs) + 0.3f * popcount(uall & ~tall & t_pn);

    // f30: Overworked enemy defender! Single enemy piece that is SOLE defender of >=2 attacked enemy pieces/pawns!
    int f30 = 0;
    const Bitboard att_by_us_targets = uall & (t_pcs | t_pn) & tall & ~tby2; // singly defended & attacked by us!
    if (more_than_one(att_by_us_targets)) {
        for (PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING}) {
            for (Bitboard bb = pos.pieces(them, pt); bb;) {
                Square dsq = pop_lsb(bb);
                Bitboard def = (pt == PAWN) ? pawn_attacks_bb(them, dsq) : attacks_bb(pt, dsq, occ);
                if (more_than_one(def & att_by_us_targets)) f30++;
            }
        }
    }
    // f31: Discovered check potential (our own pieces blocking our sliders against enemy king!)
    int f31 = popcount(t_block & pos.pieces(us));

    float arr[32] = {
        float(f0), float(f1), float(f2), float(f3),
        float(f4), float(f5), float(f6), float(f7),
        float(f8), float(f9), float(f10), float(f11), float(f12), f13,
        f14, float(f15), float(f16), f17, f18, f19,
        float(f20), float(f21), float(f22), float(f23), float(f24), float(f25),
        float(f26), float(f27), float(f28), f29, float(f30), float(f31)
    };
    for (int i = 0; i < 32; ++i) out[i] = arr[i];
}

int main(int argc, char** argv) {
    Bitboards::init();
    Position::init();
    if (argc < 3) return 1;
    std::ifstream ifs(argv[1]);
    std::ofstream ofs(argv[2], std::ios::binary);
    std::string line;
    std::vector<float> buf;
    buf.reserve(4096 * 32);
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab != std::string::npos) {
            std::string c0 = line.substr(0, tab);
            line = (c0.find('/') != std::string::npos) ? c0 : line.substr(tab + 1);
            auto tab2 = line.find('\t');
            if (tab2 != std::string::npos) line = line.substr(0, tab2);
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        Position pos;
        StateInfo st;
        pos.set(line, false, &st);
        float u[32] = {}, t[32] = {};
        if (!pos.checkers()) {
            extract_side(pos, pos.side_to_move(), u);
            extract_side(pos, ~pos.side_to_move(), t);
        }
        for (int i = 0; i < 32; ++i) buf.push_back(u[i] - t[i]);
        if (buf.size() >= 4096 * 32) {
            ofs.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(float));
            buf.clear();
        }
    }
    if (!buf.empty()) ofs.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(float));
    return 0;
}
