"""Build & run a fast C++ extractor for ALL existing SF16 classical table counts + zero-loop attack-map harmony on our 400k corpus.

Extracts 206 existing SF16 table activations (Mobility split by Q/noQ, PieceBonuses, Passed, Threats, PawnStructure)
+ 24 zero-loop attackedBy harmony counts = 230 features per position in ~3 seconds!
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TMP = Path("/tmp/build_cfeats_nightgem")

HDR = r"""
#ifndef CFEATS_ROW_H
#define CFEATS_ROW_H
#include <cstdint>
// 230 int16 feature counts (White - Black):
//   0..65:   Mobility (Q>0):  N[0..8](9), B[0..13](14), R[0..14](15), Q[0..27](28)
//   66..131: Mobility (Q==0): same layout
//   132..151: PieceBonuses (20): Outpost[N,B], ReachOutpost, UncontOutpost, MinorBehindP, KingProt[N,B],
//             BishopPawns[0..3], BishopXRayP, LongDiagB, RookOpen[0,1], RookClosed, TrappedRook, WeakQ, RookKR, BishopKR
//   152..163: Passed (12): PassedRank[1..6](6), PassedFile(1), ProxThem*w/4, ProxUs*w, FreeK*w, BlockedCand
//   164..185: Threats (22): ThrMinor[1..5](5), ThrRook[1..5](5), ThrKing, Hanging, WeakQProt, Restricted,
//             ThrSafePawn, ThrPawnPush, KnightOnQ, SliderOnQ, spare(4)
//   186..205: PawnStruct (20): Backward, Doubled, DoubledEarly, Isolated, WeakLever, WeakUnopp,
//             BlockedP[0,1], Connected[1..6](6), ConnSupport, KingOnFile[0..3](4), spare(1)
//   206..229: AtkHarmony (24): Undef[N,B,R,Q](4), PawnDef[N,B,R,Q](4), Pinned[N,B,R,Q](4),
//             CenterAtk[N,B,R,Q](4), EnemyHalfAtk[N,B,R,Q](4), KingRingAtk[N,B,R,Q](4)
struct CFeatRow {
    int16_t f[230];
};
namespace Stockfish::Eval {
    void extract_cfeats(const Position& pos, CFeatRow& out);
}
#endif
"""

EVAL_HELPER = r"""
  public:
    void extract_cfeats_impl(CFeatRow& out) {
        std::memset(&out, 0, sizeof(out));
        me = Material::probe(pos);
        pe = Pawns::probe(pos);
        initialize<WHITE>();
        initialize<BLACK>();

        const int qoff = (pos.count<QUEEN>() == 0) ? 66 : 0;
        const int mobOff[4] = {0, 9, 23, 38};
        const int mobMax[4] = {8, 13, 14, 27};

        auto do_pieces = [&](auto colorTag) {
            constexpr Color Us = decltype(colorTag)::value;
            constexpr Color Them = ~Us;
            constexpr int sgn = (Us == WHITE) ? 1 : -1;
            constexpr Direction Down = -pawn_push(Us);
            constexpr Bitboard OutpostRanks = (Us == WHITE ? Rank4BB | Rank5BB | Rank6BB : Rank5BB | Rank4BB | Rank3BB);
            constexpr Bitboard EnemyHalf = (Us == WHITE ? (Rank5BB|Rank6BB|Rank7BB|Rank8BB) : (Rank4BB|Rank3BB|Rank2BB|Rank1BB));

            auto run_pt = [&](auto ptTag) {
                constexpr PieceType Pt = decltype(ptTag)::value;
                Bitboard b1 = pos.pieces(Us, Pt);
                attackedBy[Us][Pt] = 0;
                while (b1) {
                    Square s = pop_lsb(b1);
                    Bitboard b = Pt == BISHOP ? attacks_bb<BISHOP>(s, pos.pieces() ^ pos.pieces(QUEEN))
                               : Pt ==   ROOK ? attacks_bb<  ROOK>(s, pos.pieces() ^ pos.pieces(QUEEN) ^ pos.pieces(Us, ROOK))
                                              : attacks_bb<Pt>(s, pos.pieces());
                    if (pos.blockers_for_king(Us) & s) {
                        b &= line_bb(pos.square<KING>(Us), s);
                        out.f[206 + 8 + (Pt - 2)] += sgn;
                    }
                    attackedBy2[Us] |= attackedBy[Us][ALL_PIECES] & b;
                    attackedBy[Us][Pt] |= b;
                    attackedBy[Us][ALL_PIECES] |= b;

                    if (b & kingRing[Them]) {
                        kingAttackersCount[Us]++;
                        kingAttackersWeight[Us] += KingAttackWeights[Pt];
                        kingAttacksCount[Us] += popcount(b & attackedBy[Them][KING]);
                    } else if (Pt == ROOK && (file_bb(s) & kingRing[Them]))
                        out.f[150] += sgn;
                    else if (Pt == BISHOP && (attacks_bb<BISHOP>(s, pos.pieces(PAWN)) & kingRing[Them]))
                        out.f[151] += sgn;

                    int mob = std::min(popcount(b & mobilityArea[Us]), mobMax[Pt - 2]);
                    out.f[qoff + mobOff[Pt - 2] + mob] += sgn;

                    if constexpr (Pt == BISHOP || Pt == KNIGHT) {
                        Bitboard bb = OutpostRanks & (attackedBy[Us][PAWN] | shift<Down>(pos.pieces(PAWN))) & ~pe->pawn_attacks_span(Them);
                        Bitboard targets = pos.pieces(Them) & ~pos.pieces(PAWN);
                        if (Pt == KNIGHT && (bb & s & ~CenterFiles) && !(b & targets)
                            && (!more_than_one(targets & (s & QueenSide ? QueenSide : KingSide))))
                            out.f[135] += sgn * popcount(pos.pieces(PAWN) & (s & QueenSide ? QueenSide : KingSide));
                        else if (bb & s)
                            out.f[132 + (Pt == BISHOP)] += sgn;
                        else if (Pt == KNIGHT && (bb & b & ~pos.pieces(Us)))
                            out.f[134] += sgn;
                        if (shift<Down>(pos.pieces(PAWN)) & s)
                            out.f[136] += sgn;
                        out.f[137 + (Pt == BISHOP)] -= sgn * distance(pos.square<KING>(Us), s);
                        if constexpr (Pt == BISHOP) {
                            Bitboard blocked = pos.pieces(Us, PAWN) & shift<Down>(pos.pieces());
                            out.f[139 + edge_distance(file_of(s))] -= sgn * pos.pawns_on_same_color_squares(Us, s)
                                * (!(attackedBy[Us][PAWN] & s) + popcount(blocked & CenterFiles));
                            out.f[143] -= sgn * popcount(attacks_bb<BISHOP>(s) & pos.pieces(Them, PAWN));
                            if (more_than_one(attacks_bb<BISHOP>(s, pos.pieces(PAWN)) & Center))
                                out.f[144] += sgn;
                        }
                    }
                    if constexpr (Pt == ROOK) {
                        if (pos.is_on_semiopen_file(Us, s))
                            out.f[145 + pos.is_on_semiopen_file(Them, s)] += sgn;
                        else {
                            if (pos.pieces(Us, PAWN) & shift<Down>(pos.pieces()) & file_bb(s))
                                out.f[147] -= sgn;
                            if (mob <= 3) {
                                File kf = file_of(pos.square<KING>(Us));
                                if ((kf < FILE_E) == (file_of(s) < kf))
                                    out.f[148] -= sgn * (1 + !pos.castling_rights(Us));
                            }
                        }
                    }
                    if constexpr (Pt == QUEEN) {
                        Bitboard qp;
                        if (pos.slider_blockers(pos.pieces(Them, ROOK, BISHOP), s, qp))
                            out.f[149] -= sgn;
                    }
                }
                // Attack harmony counts per piece type (post-loop using attackedBy)
                out.f[206 + 12 + (Pt - 2)] += sgn * popcount(attackedBy[Us][Pt] & Center);
                out.f[206 + 16 + (Pt - 2)] += sgn * popcount(attackedBy[Us][Pt] & EnemyHalf);
                out.f[206 + 20 + (Pt - 2)] += sgn * popcount(attackedBy[Us][Pt] & kingRing[Them]);
            };
            run_pt(std::integral_constant<PieceType, KNIGHT>{});
            run_pt(std::integral_constant<PieceType, BISHOP>{});
            run_pt(std::integral_constant<PieceType, ROOK>{});
            run_pt(std::integral_constant<PieceType, QUEEN>{});
        };
        do_pieces(std::integral_constant<Color, WHITE>{});
        do_pieces(std::integral_constant<Color, BLACK>{});

        // Undefended & pawn-defended piece status (uses full attackedBy!)
        for (int c = 0; c < 2; ++c) {
            Color us = Color(c);
            int sgn = (c == 0) ? 1 : -1;
            for (int p = 0; p < 4; ++p) {
                Bitboard pcs = pos.pieces(us, PieceType(p + 2));
                out.f[206 + 0 + p] += sgn * popcount(pcs & ~attackedBy[us][ALL_PIECES]);
                out.f[206 + 4 + p] += sgn * popcount(pcs & attackedBy[us][PAWN]);
            }
        }

        // Passed pawns
        auto do_passed = [&](auto colorTag) {
            constexpr Color Us = decltype(colorTag)::value;
            constexpr Color Them = ~Us;
            constexpr int sgn = (Us == WHITE) ? 1 : -1;
            constexpr Direction Up = pawn_push(Us);
            constexpr Direction Down = -Up;
            auto kprox = [&](Color c, Square s) { return std::min(distance(pos.square<KING>(c), s), 5); };
            Bitboard b = pe->passed_pawns(Us);
            Bitboard blockedPassers = b & shift<Down>(pos.pieces(Them, PAWN));
            if (blockedPassers) {
                Bitboard helpers = shift<Up>(pos.pieces(Us, PAWN)) & ~pos.pieces(Them)
                                 & (~attackedBy2[Them] | attackedBy[Us][ALL_PIECES]);
                b &= ~blockedPassers | shift<WEST>(helpers) | shift<EAST>(helpers);
            }
            while (b) {
                Square s = pop_lsb(b);
                int r = relative_rank(Us, s);
                if (r >= 1 && r <= 6) out.f[152 + (r - 1)] += sgn;
                out.f[158] -= sgn * edge_distance(file_of(s));
                if (r > RANK_3) {
                    int w = 5 * r - 13;
                    Square bsq = s + Up;
                    out.f[159] += sgn * ((kprox(Them, bsq) * 19 / 4) * w / 16);
                    out.f[160] -= sgn * ((kprox(Us, bsq) * 2 + (r != RANK_7 ? kprox(Us, bsq + Up) : 0)) * w / 16);
                    if (pos.empty(bsq)) {
                        Bitboard stq = forward_file_bb(Us, s);
                        Bitboard usq = passed_pawn_span(Us, s);
                        Bitboard bb = forward_file_bb(Them, s) & pos.pieces(ROOK, QUEEN);
                        if (!(pos.pieces(Them) & bb)) usq &= attackedBy[Them][ALL_PIECES] | pos.pieces(Them);
                        int k = !usq ? 36 : !(usq & ~attackedBy[Us][PAWN]) ? 30 : !(usq & stq) ? 17 : !(usq & bsq) ? 7 : 0;
                        if ((pos.pieces(Us) & bb) || (attackedBy[Us][ALL_PIECES] & bsq)) k += 5;
                        out.f[161] += sgn * (k * w / 32);
                    }
                }
            }
        };
        do_passed(std::integral_constant<Color, WHITE>{});
        do_passed(std::integral_constant<Color, BLACK>{});

        // Threats
        auto do_threats = [&](auto colorTag) {
            constexpr Color Us = decltype(colorTag)::value;
            constexpr Color Them = ~Us;
            constexpr int sgn = (Us == WHITE) ? 1 : -1;
            constexpr Direction Up = pawn_push(Us);
            constexpr Bitboard TRank3BB = (Us == WHITE ? Rank3BB : Rank6BB);
            Bitboard nonPawnEnemies = pos.pieces(Them) & ~pos.pieces(PAWN);
            Bitboard stronglyProtected = attackedBy[Them][PAWN] | (attackedBy2[Them] & ~attackedBy2[Us]);
            Bitboard defended = nonPawnEnemies & stronglyProtected;
            Bitboard weak = pos.pieces(Them) & ~stronglyProtected & attackedBy[Us][ALL_PIECES];
            if (defended | weak) {
                Bitboard b = (defended | weak) & (attackedBy[Us][KNIGHT] | attackedBy[Us][BISHOP]);
                while (b) { int pt = int(type_of(pos.piece_on(pop_lsb(b)))); if (pt >= 1 && pt <= 5) out.f[164 + pt - 1] += sgn; }
                b = weak & attackedBy[Us][ROOK];
                while (b) { int pt = int(type_of(pos.piece_on(pop_lsb(b)))); if (pt >= 1 && pt <= 5) out.f[169 + pt - 1] += sgn; }
                if (weak & attackedBy[Us][KING]) out.f[174] += sgn;
                b = ~attackedBy[Them][ALL_PIECES] | (nonPawnEnemies & attackedBy2[Us]);
                out.f[175] += sgn * popcount(weak & b);
                out.f[176] += sgn * popcount(weak & attackedBy[Them][QUEEN]);
            }
            out.f[177] += sgn * popcount(attackedBy[Them][ALL_PIECES] & ~stronglyProtected & attackedBy[Us][ALL_PIECES]);
            Bitboard safe = ~attackedBy[Them][ALL_PIECES] | attackedBy[Us][ALL_PIECES];
            out.f[178] += sgn * popcount(pawn_attacks_bb<Us>(pos.pieces(Us, PAWN) & safe) & nonPawnEnemies);
            Bitboard bp = shift<Up>(pos.pieces(Us, PAWN)) & ~pos.pieces();
            bp |= shift<Up>(bp & TRank3BB) & ~pos.pieces();
            bp &= ~attackedBy[Them][PAWN] & safe;
            out.f[179] += sgn * popcount(pawn_attacks_bb<Us>(bp) & nonPawnEnemies);
            if (pos.count<QUEEN>(Them) == 1) {
                int qi = 1 + (pos.count<QUEEN>() == 1);
                Square s = pos.square<QUEEN>(Them);
                Bitboard sf = mobilityArea[Us] & ~pos.pieces(Us, PAWN) & ~stronglyProtected;
                out.f[180] += sgn * popcount(attackedBy[Us][KNIGHT] & attacks_bb<KNIGHT>(s) & sf) * qi;
                Bitboard sl = (attackedBy[Us][BISHOP] & attacks_bb<BISHOP>(s, pos.pieces()))
                            | (attackedBy[Us][ROOK] & attacks_bb<ROOK>(s, pos.pieces()));
                out.f[181] += sgn * popcount(sl & sf & attackedBy2[Us]) * qi;
            }
        };
        do_threats(std::integral_constant<Color, WHITE>{});
        do_threats(std::integral_constant<Color, BLACK>{});

        // Pawn structure counts (exact pawns.cpp definitions)
        auto do_pawns = [&](auto colorTag) {
            constexpr Color Us = decltype(colorTag)::value;
            constexpr Color Them = ~Us;
            constexpr int sgn = (Us == WHITE) ? 1 : -1;
            constexpr Direction Up = pawn_push(Us);
            constexpr Direction Down = -Up;
            Bitboard ourP = pos.pieces(Us, PAWN), theirP = pos.pieces(Them, PAWN);
            Bitboard b = ourP;
            while (b) {
                Square s = pop_lsb(b);
                Rank r = relative_rank(Us, s);
                Bitboard opposed = theirP & forward_file_bb(Us, s);
                Bitboard blocked = theirP & (s + Up);
                Bitboard lever = theirP & pawn_attacks_bb(Us, s);
                Bitboard leverPush = theirP & pawn_attacks_bb(Us, s + Up);
                Bitboard doubled = ourP & (s - Up);
                Bitboard neigh = ourP & adjacent_files_bb(s);
                Bitboard phalanx = neigh & rank_bb(s);
                Bitboard support = neigh & rank_bb(s - Up);
                if (doubled && !(ourP & shift<Down>(theirP | pawn_attacks_bb<Them>(theirP))))
                    out.f[188] -= sgn;
                bool backward = !(neigh & forward_ranks_bb(Them, s + Up)) && (leverPush | blocked);
                if (support | phalanx) {
                    if (r >= 1 && r <= 6) out.f[194 + (r - 1)] += sgn * (2 + bool(phalanx) - bool(opposed));
                    out.f[200] += sgn * popcount(support);
                } else if (!neigh) {
                    if (opposed && (ourP & forward_file_bb(Them, s)) && !(theirP & adjacent_files_bb(s)))
                        out.f[187] -= sgn;
                    else {
                        out.f[189] -= sgn;
                        if (!opposed) out.f[191] -= sgn;
                    }
                } else if (backward) {
                    out.f[186] -= sgn;
                    if (!opposed && (~(FileABB | FileHBB) & s)) out.f[191] -= sgn;
                }
                if (!support) {
                    if (doubled) out.f[187] -= sgn;
                    if (more_than_one(lever)) out.f[190] -= sgn;
                }
                if (blocked && r >= RANK_5 && r <= RANK_6)
                    out.f[192 + (r - RANK_5)] += sgn;
            }
            Square ksq = pos.square<KING>(Us);
            out.f[201 + pos.is_on_semiopen_file(Us, ksq) * 2 + pos.is_on_semiopen_file(Them, ksq)] -= sgn;
        };
        do_pawns(std::integral_constant<Color, WHITE>{});
        do_pawns(std::integral_constant<Color, BLACK>{});
    }
"""

EXTRACT_FN = r"""
void Eval::extract_cfeats(const Position& pos, CFeatRow& out) {
    if (pos.checkers()) { std::memset(&out, 0, sizeof(out)); return; }
    Evaluation<NO_TRACE> ev(pos);
    ev.extract_cfeats_impl(out);
}
"""

MAIN_CPP = r"""
#include <atomic>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include "bitboard.h"
#include "endgame.h"
#include "evaluate.h"
#include "position.h"
#include "psqt.h"
#include "search.h"
#include "thread.h"
#include "uci.h"
#include "cfeats_row.h"

using namespace Stockfish;

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: extract_cfeats <fens> <out.bin>\n"; return 1; }
    UCI::init(Options);
    Bitboards::init();
    Position::init();
    PSQT::init();
    Endgames::init();
    Options["Use NNUE"] = false;
    Threads.set(4);
    Eval::NNUE::init();

    std::ifstream ifs(argv[1]);
    std::vector<std::string> fens;
    std::string line;
    while (std::getline(ifs, line)) if (!line.empty()) fens.push_back(line);
    size_t N = fens.size();
    std::vector<CFeatRow> out(N);
    std::atomic<size_t> cur{0};

    auto worker = [&](int tid) {
        Thread* th = *(Threads.begin() + tid);
        while (true) {
            size_t s = cur.fetch_add(256);
            if (s >= N) break;
            size_t e = std::min(N, s + 256);
            for (size_t i = s; i < e; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st, th);
                Eval::extract_cfeats(pos, out[i]);
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();

    std::ofstream ofs(argv[2], std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(CFeatRow));
    std::cerr << "Extracted 230 classical features for " << N << " FENs -> " << argv[2] << "\n";
    Threads.set(0);
    return 0;
}
"""


def main() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    shutil.copytree(BASE / "trees" / "t_3254", TMP)
    src = TMP / "src"
    (src / "cfeats_row.h").write_text(HDR)
    ev_p = src / "evaluate.cpp"
    ev = ev_p.read_text()
    ev = ev.replace('#include "evaluate.h"', '#include "evaluate.h"\n#include "cfeats_row.h"', 1)
    ev = ev.replace("    Value value();", "    Value value();\n" + EVAL_HELPER, 1)
    ev = ev.replace("} // namespace Eval", "} // namespace Eval\n" + EXTRACT_FN, 1)
    ev_p.write_text(ev)
    (src / "main.cpp").write_text(MAIN_CPP)

    subprocess.run(
        ["nice", "-n", "10", "make", "-j4", "all", "ARCH=apple-silicon", "COMP=clang", "optimize=yes", "debug=no", "lto=no", 'EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF'],
        cwd=src, check=True,
    )
    shutil.copy2(src / "stockfish", HERE / "extract_cfeats")
    shutil.rmtree(TMP)
    print("Built analysis/extract_cfeats successfully!", flush=True)


if __name__ == "__main__":
    main()
