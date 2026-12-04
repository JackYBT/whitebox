// tools/extract_v3_zeronps.cpp — Companion 0.00%-NPS Wave 3 Mechanistic Feature Extractor over 1.4M corpus_v7.
// Extracts 3 documented SF19 zero-NPS mechanistic blocks (analysis/05_sf19_internal_mechanisms.txt):
//   E0 (56 sparse slots)  : SF19_MAT_IMBAL (8-bucket material ratios + L1-Hessian diminishing returns & synergies, cached in Material::probe!)
//   E1 (104 sparse slots) : SF19_MOBILITY_Q (Queens-On vs Queenless Knight/Bishop/Rook/Queen mobility, replaces SF16 MobilityBonus at 0.00% NPS!)
//   E2 (16 dense floats)  : SF19_CLASSICAL_TERMS (exact SF16 MG & EG scores of imbalance, pawns, pieces, mobility, king, passed, threats, space!)
// Total sparse extra slots = 160 (0..55 = E0, 56..159 = E1). Dense terms = 16 floats/row.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

// Exposed by tools/eval_terms_hook.cpp (exact copy of t3254/src/evaluate.cpp with thread_local hook)
namespace Stockfish::EvalTermsHook {
    extern thread_local Score last_terms[8]; // 0:imbal, 1:pawns, 2:pieces, 3:mob, 4:king, 5:passed, 6:threats, 7:space
    extern thread_local bool  was_lazy1;
    extern thread_local bool  was_lazy2;
}

static constexpr int E0_OFF = 0;
static constexpr int E0_SZ  = 56;
static constexpr int E1_OFF = 56;
static constexpr int E1_SZ  = 104;
static constexpr int E_TOT  = 160;

struct ERowBuf {
    int16_t acc[E_TOT];
    uint16_t touched[256];
    int n_touched = 0;
    inline void add(int slot, int delta) {
        if (slot < 0 || delta == 0) return;
        assert(slot < E_TOT);
        if (acc[slot] == 0) touched[n_touched++] = uint16_t(slot);
        acc[slot] += int16_t(delta);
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

static void extract_e0_e1(const Position& pos, const Pawns::Entry* pe, ERowBuf& rb) {
    const int wc[5] = {
        pos.count<PAWN>(WHITE), pos.count<KNIGHT>(WHITE), pos.count<BISHOP>(WHITE),
        pos.count<ROOK>(WHITE), pos.count<QUEEN>(WHITE)
    };
    const int bc[5] = {
        pos.count<PAWN>(BLACK), pos.count<KNIGHT>(BLACK), pos.count<BISHOP>(BLACK),
        pos.count<ROOK>(BLACK), pos.count<QUEEN>(BLACK)
    };
    const int totalPcs = popcount(pos.pieces());
    const int totP = wc[0] + bc[0];
    const int units = std::min(wc[1] + bc[1] + wc[2] + bc[2] + 2*(wc[3] + bc[3]) + 4*(wc[4] + bc[4]), 24);
    const int phReg = phase_nl_regime(totalPcs, wc[4], bc[4], units);

    // E0: SF19_MAT_IMBAL (0..55)
    for (int pt = 0; pt < 5; ++pt) {
        rb.add(E0_OFF + pt, wc[pt] - bc[pt]);
        if (phReg >= 0) rb.add(E0_OFF + 5 + phReg * 5 + pt, wc[pt] - bc[pt]);
    }
    int bpDiff = (wc[2] >= 2 ? 1 : 0) - (bc[2] >= 2 ? 1 : 0);
    rb.add(E0_OFF + 20, bpDiff);
    rb.add(E0_OFF + 21, bpDiff * totP);
    for (int pt = 1; pt <= 4; ++pt)
        rb.add(E0_OFF + 21 + pt, (wc[pt] - bc[pt]) * totP); // 22..25: N,B,R,Q x totP

    // 26..40: Own x Own quadratic (15 slots, 0 <= i <= j < 5)
    int qid = 26;
    for (int i = 0; i < 5; ++i)
        for (int j = i; j < 5; ++j)
            rb.add(E0_OFF + qid++, wc[i] * wc[j] - bc[i] * bc[j]);

    // 41..50: Own x Opp cross-imbalance (10 antisymmetric slots, 0 <= i < j < 5)
    int cid = 41;
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            rb.add(E0_OFF + cid++, wc[i] * bc[j] - bc[i] * wc[j]);

    // 51..55: Opposite-colored bishops, 0/1 pawn drawishness, trade-down when ahead
    int pDiff = wc[0] - bc[0];
    if (pos.opposite_bishops()) {
        bool pureOCB = (wc[1] + bc[1] + wc[3] + bc[3] + wc[4] + bc[4] == 0);
        int clp = std::clamp(pDiff, -4, 4);
        rb.add(E0_OFF + (pureOCB ? 51 : 52), clp);
    }
    rb.add(E0_OFF + 53, (wc[0] == 0 ? 1 : 0) - (bc[0] == 0 ? 1 : 0));
    rb.add(E0_OFF + 54, (wc[0] == 1 ? 1 : 0) - (bc[0] == 1 ? 1 : 0));
    if (pDiff != 0) rb.add(E0_OFF + 55, (pDiff > 0 ? 1 : -1) * units);

    // E1: SF19_MOBILITY_Q (56..159) — bit-exact mirror of evaluate.cpp mobilityArea & pieces<Us, Pt>()!
    const int q_off = (wc[4] + bc[4] == 0) ? 1 : 0;
    const Bitboard occ = pos.pieces();
    for (int ci = 0; ci < 2; ++ci) {
        Color us = Color(ci), them = ~us;
        int sgn = (us == WHITE) ? 1 : -1;
        Bitboard lowRanks = (us == WHITE ? (Rank2BB | Rank3BB) : (Rank7BB | Rank6BB));
        Bitboard blockedOrLow = pos.pieces(us, PAWN) & ((us == WHITE ? shift<SOUTH>(occ) : shift<NORTH>(occ)) | lowRanks);
        Bitboard mobArea = ~(blockedOrLow | pos.pieces(us, KING, QUEEN) | pos.blockers_for_king(us) | pe->pawn_attacks(them));
        Bitboard blockers = pos.blockers_for_king(us);
        Square ksq = pos.square<KING>(us);

        // Knight (mob 0..8 -> 0..8 if q_off=0, 9..17 if q_off=1)
        Bitboard b1 = pos.pieces(us, KNIGHT);
        while (b1) {
            Square s = pop_lsb(b1);
            Bitboard b = attacks_bb<KNIGHT>(s);
            if (blockers & s) b &= line_bb(ksq, s);
            int mob = std::min(popcount(b & mobArea), 8);
            rb.add(E1_OFF + q_off * 9 + mob, sgn);
        }
        // Bishop (mob 0..13 -> 18..31 if q_off=0, 32..45 if q_off=1)
        b1 = pos.pieces(us, BISHOP);
        while (b1) {
            Square s = pop_lsb(b1);
            Bitboard b = attacks_bb<BISHOP>(s, occ ^ pos.pieces(QUEEN));
            if (blockers & s) b &= line_bb(ksq, s);
            int mob = std::min(popcount(b & mobArea), 13);
            rb.add(E1_OFF + 18 + q_off * 14 + mob, sgn);
        }
        // Rook (mob 0..14 -> 46..60 if q_off=0, 61..75 if q_off=1)
        b1 = pos.pieces(us, ROOK);
        while (b1) {
            Square s = pop_lsb(b1);
            Bitboard b = attacks_bb<ROOK>(s, occ ^ pos.pieces(QUEEN) ^ pos.pieces(us, ROOK));
            if (blockers & s) b &= line_bb(ksq, s);
            int mob = std::min(popcount(b & mobArea), 14);
            rb.add(E1_OFF + 46 + q_off * 15 + mob, sgn);
        }
        // Queen (mob 0..27 -> 76..103, only when q_off == 0)
        b1 = pos.pieces(us, QUEEN);
        while (b1) {
            Square s = pop_lsb(b1);
            Bitboard b = attacks_bb<QUEEN>(s, occ);
            if (blockers & s) b &= line_bb(ksq, s);
            int mob = std::min(popcount(b & mobArea), 27);
            rb.add(E1_OFF + 76 + mob, sgn);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: extract_v3_zeronps <fens> <out_pref> [threads=4]\n"; return 1; }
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
    std::cerr << "Extracting V3 zero-NPS features (E0=56, E1=104, E2=16 floats) on " << N << " FENs...\n";

    std::vector<float> terms_out(N * 16, 0.0f);
    struct ChunkOut { std::vector<int32_t> row_nnz; std::vector<uint16_t> idx; std::vector<int8_t> val; };
    std::vector<ChunkOut> chunks(nthreads);

    auto worker = [&](int tid) {
        size_t lo = (N * tid) / nthreads, hi = (N * (tid + 1)) / nthreads;
        auto& co = chunks[tid];
        co.row_nnz.resize(hi - lo, 0);
        co.idx.reserve((hi - lo) * 48);
        co.val.reserve((hi - lo) * 48);
        Thread* th = *(Threads.begin() + tid);
        StateInfo st;
        Position pos;
        ERowBuf rb;
        std::fill(std::begin(rb.acc), std::end(rb.acc), 0);

        for (size_t i = lo; i < hi; ++i) {
            pos.set(fens[i], false, &st, th);
            if (pos.checkers()) continue;
            Material::Entry* me = Material::probe(pos);
            if (me->specialized_eval_exists()) continue;
            Pawns::Entry* pe = Pawns::probe(pos);

            // Reset hook & evaluate to get exact classical component scores
            for (int t = 0; t < 8; ++t) EvalTermsHook::last_terms[t] = SCORE_ZERO;
            EvalTermsHook::was_lazy1 = false;
            EvalTermsHook::was_lazy2 = false;
            (void)Eval::evaluate(pos);
            for (int t = 0; t < 8; ++t) {
                terms_out[i * 16 + t * 2 + 0] = float(mg_value(EvalTermsHook::last_terms[t]));
                terms_out[i * 16 + t * 2 + 1] = float(eg_value(EvalTermsHook::last_terms[t]));
            }

            size_t before = co.idx.size();
            extract_e0_e1(pos, pe, rb);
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
    std::cerr << "V3 extra CSR nonzeros: " << cur << " (avg " << (double(cur) / N) << " nnz/row).\n";

    { std::ofstream f(out_pref + "_terms.f32", std::ios::binary); f.write(reinterpret_cast<const char*>(terms_out.data()), terms_out.size() * sizeof(float)); }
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
