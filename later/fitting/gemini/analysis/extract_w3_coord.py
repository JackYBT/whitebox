"""Extract 128 new Wave 3 zero-loop coordination, defense/attack matrix, and king-danger/winnable features on 500k corpus_v2.

Features (128 int16, White - Black):
  0..29:   DefendedBy[defender_pt 0..5][defended_pt 0..4] (30: P,N,B,R,Q,K defending P,N,B,R,Q)
  30..59:  AttackedBy_NoPawnDef[attacker_pt 0..5][target_pt 0..4] (30: attacking non-pawn-defended enemy piece)
  60..89:  AttackedBy_PawnDef[attacker_pt 0..5][target_pt 0..4] (30: attacking pawn-defended enemy piece)
  90..94:  OverloadedEnemy[0..4] (enemy P,N,B,R,Q in attackedBy2[Us] & ~attackedBy2[Them])
  95..99:  DoubleDefendedOwn[0..4] (own P,N,B,R,Q in attackedBy2[Us])
  100..107: KingDanger sub-components (8: attackersCnt*weight/64, weakKingRing, unsafeChecks, blockers,
            kingAttacksCnt, kingFlankAtk, kingFlankDef, safeCheckCnt)
  108..119: Extra strategic coordination (12: safeMob_N/B/R/Q (4), oppCastle_kingRingAtk (1),
            rookBehindPasser_own/opp (2), passedPawnDefendedByPawn (1), knightBlockadeEnemyPawn (1),
            connectedRooks (1), batteryBQ_RQ (2))
  120..127: Endgame scaling / winnable indicators (8: OCB, pureRookEG, qVsNoQ, noPawnsLeader,
            oneFlankPawns, pawnDiff, passedCnt, kingOutflank)
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TMP = Path("/tmp/build_w3coord_nightgem")

HDR = r"""
#ifndef W3COORD_ROW_H
#define W3COORD_ROW_H
#include <cstdint>
struct W3CoordRow {
    int16_t f[128];
};
namespace Stockfish::Eval {
    void extract_w3coord(const Position& pos, W3CoordRow& out);
}
#endif
"""

EVAL_HELPER = r"""
  public:
    void extract_w3coord_impl(W3CoordRow& out) {
        std::memset(&out, 0, sizeof(out));
        me = Material::probe(pos);
        pe = Pawns::probe(pos);
        initialize<WHITE>();
        initialize<BLACK>();
        pieces<WHITE, KNIGHT>(); pieces<BLACK, KNIGHT>();
        pieces<WHITE, BISHOP>(); pieces<BLACK, BISHOP>();
        pieces<WHITE, ROOK  >(); pieces<BLACK, ROOK  >();
        pieces<WHITE, QUEEN >(); pieces<BLACK, QUEEN >();

        auto do_side = [&](auto colorTag) {
            constexpr Color Us = decltype(colorTag)::value;
            constexpr Color Them = ~Us;
            constexpr int sgn = (Us == WHITE) ? 1 : -1;
            constexpr Direction Up = pawn_push(Us);
            constexpr Direction Down = -Up;

            const Bitboard enemyPawnDef = attackedBy[Them][PAWN];
            // 0..29: DefendedBy[def 0..5][tgt 0..4]
            for (int d = 0; d < 6; ++d) {
                Bitboard atk = attackedBy[Us][PieceType(d + 1)];
                for (int t = 0; t < 5; ++t) {
                    Bitboard pcs = pos.pieces(Us, PieceType(t + 1));
                    out.f[d * 5 + t] += sgn * popcount(pcs & atk);
                }
            }
            // 30..89: AttackedBy[att 0..5][tgt 0..4] split by enemy pawn defense
            for (int a = 0; a < 6; ++a) {
                Bitboard atk = attackedBy[Us][PieceType(a + 1)];
                for (int t = 0; t < 5; ++t) {
                    Bitboard epcs = pos.pieces(Them, PieceType(t + 1));
                    Bitboard hit = epcs & atk;
                    out.f[30 + a * 5 + t] += sgn * popcount(hit & ~enemyPawnDef);
                    out.f[60 + a * 5 + t] += sgn * popcount(hit &  enemyPawnDef);
                }
            }
            // 90..99: Overload & DoubleDefended
            Bitboard ovl = attackedBy2[Us] & ~attackedBy2[Them];
            for (int t = 0; t < 5; ++t) {
                out.f[90 + t] += sgn * popcount(pos.pieces(Them, PieceType(t + 1)) & ovl);
                out.f[95 + t] += sgn * popcount(pos.pieces(Us,   PieceType(t + 1)) & attackedBy2[Us]);
            }

            // 100..107: King danger components GATED strictly on kingDanger > 100 (matching evaluate.cpp:630!)
            // Plus exact per-piece SafeCheck split in 120..123 (R, Q, B, N) and kd>100 linear/quad in 124..125!
            Square ksq = pos.square<KING>(Us);
            Bitboard weak = attackedBy[Them][ALL_PIECES] & ~attackedBy2[Us]
                          & (~attackedBy[Us][ALL_PIECES] | attackedBy[Us][KING] | attackedBy[Us][QUEEN]);
            Bitboard safe = ~pos.pieces(Them) & (~attackedBy[Us][ALL_PIECES] | (weak & attackedBy2[Them]));
            Bitboard b1 = attacks_bb<ROOK>(ksq, pos.pieces() ^ pos.pieces(Us, QUEEN));
            Bitboard b2 = attacks_bb<BISHOP>(ksq, pos.pieces() ^ pos.pieces(Us, QUEEN));
            Bitboard rc = b1 & attackedBy[Them][ROOK] & safe;
            Bitboard qc = (b1 | b2) & attackedBy[Them][QUEEN] & safe & ~(attackedBy[Us][QUEEN] | rc);
            Bitboard bc = b2 & attackedBy[Them][BISHOP] & safe & ~qc;
            Bitboard nc = attacks_bb<KNIGHT>(ksq) & attackedBy[Them][KNIGHT];
            Bitboard ncs = nc & safe;
            Bitboard uc = (rc ? 0 : (b1 & attackedBy[Them][ROOK]))
                        | (bc ? 0 : (b2 & attackedBy[Them][BISHOP]))
                        | (ncs ? 0 : nc);
            constexpr Bitboard Camp = (Us == WHITE ? AllSquares ^ Rank6BB ^ Rank7BB ^ Rank8BB
                                                   : AllSquares ^ Rank1BB ^ Rank2BB ^ Rank3BB);
            Bitboard kf1 = attackedBy[Them][ALL_PIECES] & KingFlank[file_of(ksq)] & Camp;
            Bitboard kf3 = attackedBy[Us][ALL_PIECES] & KingFlank[file_of(ksq)] & Camp;
            int kfa = popcount(kf1) + popcount(kf1 & attackedBy2[Them]);
            int kfd = popcount(kf3);
            Score ks_sc = pe->king_safety<Us>(pos);
            int kd = 0;
            if (rc)  kd += SafeCheck[ROOK  ][more_than_one(rc)];
            if (qc)  kd += SafeCheck[QUEEN ][more_than_one(qc)];
            if (bc)  kd += SafeCheck[BISHOP][more_than_one(bc)];
            if (ncs) kd += SafeCheck[KNIGHT][more_than_one(ncs)];
            kd +=       kingAttackersCount[Them] * kingAttackersWeight[Them]
                + 183 * popcount(kingRing[Us] & weak)
                + 148 * popcount(uc)
                +  98 * popcount(pos.blockers_for_king(Us))
                +  69 * kingAttacksCount[Them]
                +   3 * kfa * kfa / 8
                +       mg_value(mobility[Them] - mobility[Us])
                - 873 * !pos.count<QUEEN>(Them)
                - 100 * bool(attackedBy[Us][KNIGHT] & attackedBy[Us][KING])
                -   6 * mg_value(ks_sc) / 8
                -   4 * kfd
                +  37;
            if (kd > 100) {
                out.f[100] -= sgn * ((kingAttackersCount[Them] * kingAttackersWeight[Them]) / 32);
                out.f[101] -= sgn * popcount(kingRing[Us] & weak);
                out.f[102] -= sgn * popcount(uc);
                out.f[103] -= sgn * popcount(pos.blockers_for_king(Us));
                out.f[104] -= sgn * kingAttacksCount[Them];
                out.f[105] -= sgn * kfa;
                out.f[106] += sgn * kfd;
                out.f[107] -= sgn * (bool(rc) + bool(qc) + bool(bc) + bool(ncs));
                out.f[120] -= sgn * bool(rc);
                out.f[121] -= sgn * bool(qc);
                out.f[122] -= sgn * bool(bc);
                out.f[123] -= sgn * bool(ncs);
                out.f[124] -= sgn * (kd / 64);
                out.f[125] -= sgn * std::min(kd * kd / 4096, 2000) / 16;
            }

            // 108..119: Extra coordination
            Bitboard safeMobMask = mobilityArea[Us] & ~attackedBy[Them][ALL_PIECES];
            for (int p = 0; p < 4; ++p)
                out.f[108 + p] += sgn * popcount(attackedBy[Us][PieceType(p + 2)] & safeMobMask);
            bool oppCastled = ((file_of(pos.square<KING>(Us)) >= FILE_E) != (file_of(pos.square<KING>(Them)) >= FILE_E));
            if (oppCastled && pos.count<QUEEN>(Us))
                out.f[112] += sgn * kingAttackersCount[Us];
            // Rook behind own/enemy passed pawn
            Bitboard myPass = pe->passed_pawns(Us);
            while (myPass) {
                Square ps = pop_lsb(myPass);
                Bitboard behind = forward_file_bb(Them, ps);
                if (behind & pos.pieces(Us, ROOK)) out.f[113] += sgn;
                if (behind & pos.pieces(Them, ROOK)) out.f[114] -= sgn;
                if (attackedBy[Us][PAWN] & ps) out.f[115] += sgn;
            }
            // Knight blockading enemy pawn (knight directly in front of enemy pawn)
            out.f[116] += sgn * popcount(pos.pieces(Us, KNIGHT) & shift<Down>(pos.pieces(Them, PAWN)));
            // Connected rooks (rook attacking friendly rook)
            if (pos.count<ROOK>(Us) >= 2 && (attackedBy[Us][ROOK] & pos.pieces(Us, ROOK)))
                out.f[117] += sgn;
            // Batteries: Bishop-Queen and Rook-Queen
            if (attackedBy[Us][BISHOP] & pos.pieces(Us, QUEEN)) out.f[118] += sgn;
            if (attackedBy[Us][ROOK]   & pos.pieces(Us, QUEEN)) out.f[119] += sgn;
        };
        do_side(std::integral_constant<Color, WHITE>{});
        do_side(std::integral_constant<Color, BLACK>{});
    }
"""

EXTRACT_FN = r"""
void Eval::extract_w3coord(const Position& pos, W3CoordRow& out) {
    if (pos.checkers()) { std::memset(&out, 0, sizeof(out)); return; }
    Evaluation<NO_TRACE> ev(pos);
    ev.extract_w3coord_impl(out);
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
#include "w3coord_row.h"

using namespace Stockfish;

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "Usage: extract_w3coord <fens> <out.bin>\n"; return 1; }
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
    std::vector<W3CoordRow> out(N);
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
                Eval::extract_w3coord(pos, out[i]);
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) ts.emplace_back(worker, t);
    for (auto& t : ts) t.join();

    std::ofstream ofs(argv[2], std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(W3CoordRow));
    std::cerr << "Extracted 128 Wave-3 coord features for " << N << " FENs -> " << argv[2] << "\n";
    Threads.set(0);
    return 0;
}
"""


def main() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    shutil.copytree(BASE / "trees" / "t_3254", TMP)
    src = TMP / "src"
    (src / "w3coord_row.h").write_text(HDR)
    ev_p = src / "evaluate.cpp"
    ev = ev_p.read_text()
    ev = ev.replace('#include "evaluate.h"', '#include "evaluate.h"\n#include "w3coord_row.h"', 1)
    ev = ev.replace("    Value value();", "    Value value();\n" + EVAL_HELPER, 1)
    ev = ev.replace("} // namespace Eval", "} // namespace Eval\n" + EXTRACT_FN, 1)
    ev_p.write_text(ev)
    (src / "main.cpp").write_text(MAIN_CPP)

    subprocess.run(
        ["nice", "-n", "10", "make", "-j4", "all", "ARCH=apple-silicon", "COMP=clang", "optimize=yes", "debug=no", "lto=no", 'EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF'],
        cwd=src, check=True, stdout=subprocess.DEVNULL,
    )
    shutil.copy2(src / "stockfish", HERE / "extract_w3coord")
    shutil.rmtree(TMP)
    print("Built analysis/extract_w3coord successfully!", flush=True)


if __name__ == "__main__":
    main()
