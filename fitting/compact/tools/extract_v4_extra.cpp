// tools/extract_v4_extra.cpp — Companion Wave 4 Mechanistic Feature Extractor over 1.4M corpus_v7.
// Extracts 2 strictly zero-mean mechanistic blocks documented in analysis/06_oppflank_and_phase6.txt:
//   V4_0 (1,056 slots): B_PHASE_NL6 — 6 mutually-exclusive chess phases (Opening B7, Early-MG B6,
//                       Asym-Q MG, Core/Late-MG B3-5, Queenless-MG, Late-EG B0-2) x 176 folded PSQT.
//   V4_1 (2,432 slots): B_K4Z_OPPFLK — 4 back-rank king states (g1, h1/g2/h2, f1, e1/e2/f2) x 608
//                       active when BOTH kings sit on back two ranks (kr<=1, oppKr<=1) on OPPOSITE wings!
// Total sparse slots = 3,488 (0..1055 = PHASE_NL6, 1056..3487 = K4Z_OPPFLK).
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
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

static constexpr int V4_PH6_OFF = 0;
static constexpr int V4_PH6_SZ  = 1056; // 6 x 176
static constexpr int V4_OPF_OFF = 1056;
static constexpr int V4_OPF_SZ  = 2432; // 4 x 608
static constexpr int V4_TOT     = 3488;

static inline int phase_nl6_regime(int totalPcs, int wQ, int bQ) {
    if (totalPcs <= 12) return 5;                   // Late Endgame (B0-2)
    if (wQ == 0 && bQ == 0) return 4;               // Queenless Middlegame
    if ((wQ == 0) != (bQ == 0)) return 2;           // Asymmetric-Queen Middlegame
    if (totalPcs >= 27) return 0;                   // Opening (B7)
    if (totalPcs >= 23) return 1;                   // Early Middlegame (B6)
    return 3;                                       // Core/Late Middlegame (B3-5)
}

static inline int king_zone_4_oppflk(int kr, int kf) {
    // Only called when kr <= 1!
    int ef = kf < 4 ? kf : 7 - kf;
    if (kr == 0) return ef == 1 ? 0 : (ef == 0 ? 1 : (ef == 2 ? 2 : 3));
    return ef <= 1 ? 1 : 3;
}

struct V4RowBuf {
    int16_t acc[V4_TOT];
    uint16_t touched[256];
    int n_touched = 0;
    inline void add(int slot, int delta) {
        if (slot < 0 || delta == 0) return;
        assert(slot < V4_TOT);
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

static void extract_v4(const Position& pos, V4RowBuf& rb) {
    const Bitboard occ = pos.pieces();
    const int totalPcs = popcount(occ);
    const int wQ = pos.count<QUEEN>(WHITE), bQ = pos.count<QUEEN>(BLACK);
    const int ph6 = phase_nl6_regime(totalPcs, wQ, bQ);

    // V4_0: PHASE_NL6 (0..1055)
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
            if (sl >= 0) rb.add(V4_PH6_OFF + ph6 * 176 + sl, sgn);
        }
    }

    // V4_1: K4Z_OPPFLK (1056..3487) — active when BOTH kings on back two ranks & opposite wings!
    const Square wk = pos.square<KING>(WHITE), bk = pos.square<KING>(BLACK);
    const int wkr = int(wk) >> 3, wkf = int(wk) & 7;
    const int rbk = int(bk) ^ 56, bkr = rbk >> 3, bkf = rbk & 7;
    if (wkr <= 1 && bkr <= 1 && ((wkf >= 4) != (bkf >= 4))) {
        const int hflipW = (wkf >= 4) ? 7 : 0;
        const int hflipB = (bkf >= 4) ? 7 : 0;
        const int z4W = king_zone_4_oppflk(wkr, wkf);
        const int z4B = king_zone_4_oppflk(bkr, bkf);
        Bitboard b = occ ^ pos.pieces(KING);
        while (b) {
            Square sq = pop_lsb(b);
            Piece pc = pos.piece_on(sq);
            int pt0 = int(type_of(pc)) - 1;
            int is_oppW = (color_of(pc) == WHITE) ? 0 : 1;
            int is_oppB = 1 - is_oppW;
            int msqW = int(sq) ^ hflipW;
            int msqB = (int(sq) ^ 56) ^ hflipB;
            int slW = kpsq_slot_608(is_oppW, pt0, msqW);
            int slB = kpsq_slot_608(is_oppB, pt0, msqB);
            if (slW >= 0) rb.add(V4_OPF_OFF + z4W * 608 + slW, +1);
            if (slB >= 0) rb.add(V4_OPF_OFF + z4B * 608 + slB, -1);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: extract_v4_extra <fens> <out_pref> [threads=4]\n"; return 1; }
    std::string fen_path = argv[1], out_pref = argv[2];
    int nthreads = argc >= 4 ? std::min(4, std::stoi(argv[3])) : 4;

    UCI::init(Options); Bitboards::init(); Position::init(); PSQT::init();
    Bitbases::init(); Endgames::init();
    Threads.set(nthreads);

    std::vector<std::string> fens;
    fens.reserve(1400000);
    {
        std::ifstream ifs(fen_path); std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            auto tab = line.find('\t');
            if (tab != std::string::npos) line = line.substr(0, tab);
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) fens.push_back(std::move(line));
        }
    }
    size_t N = fens.size();
    std::cerr << "Extracting V4 extra (PHASE_NL6=1056, K4Z_OPPFLK=2432) on " << N << " FENs...\n";

    struct ChunkOut { std::vector<int32_t> row_nnz; std::vector<uint16_t> idx; std::vector<int8_t> val; };
    std::vector<ChunkOut> chunks(nthreads);

    auto worker = [&](int tid) {
        size_t lo = (N * tid) / nthreads, hi = (N * (tid + 1)) / nthreads;
        auto& co = chunks[tid];
        co.row_nnz.resize(hi - lo, 0);
        co.idx.reserve((hi - lo) * 40);
        co.val.reserve((hi - lo) * 40);
        Thread* th = *(Threads.begin() + tid);
        StateInfo st;
        Position pos;
        V4RowBuf rb;
        std::fill(std::begin(rb.acc), std::end(rb.acc), 0);

        for (size_t i = lo; i < hi; ++i) {
            pos.set(fens[i], false, &st, th);
            if (pos.checkers()) continue;
            Material::Entry* me = Material::probe(pos);
            if (me->specialized_eval_exists()) continue;
            size_t before = co.idx.size();
            extract_v4(pos, rb);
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
    std::cerr << "V4 extra CSR nonzeros: " << cur << " (avg " << (double(cur) / N) << " nnz/row).\n";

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
