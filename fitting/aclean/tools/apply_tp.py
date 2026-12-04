"""Apply the night-claude named-number edits to a clean SF16+T3254 tree. Usage: apply_tp.py SRC_DIR"""
import sys, re
src = sys.argv[1]
baked = len(sys.argv) > 2 and sys.argv[2] == "baked"
def edit(fn, pairs):
    p = f"{src}/{fn}"; t = open(p).read()
    for a, b in pairs:
        assert t.count(a) == 1, (fn, a, t.count(a))
        t = t.replace(a, b)
    open(p, "w").write(t)
edit("search.cpp", [
 ('#include "uci.h"\n', '#include "uci.h"\n#include "tp.h"\n'),
 ("return Value(140 * (d - improving));", "return Value(TP::FutMargin * (d - improving));"),
 ("return (r + 1372 - int(delta) * 1073 / int(rootDelta)) / 1024", "return (r + TP::LmrBase - int(delta) * TP::LmrDeltaMul / int(rootDelta)) / 1024"),
 ("Reductions[i] = int((20.57 + std::log(Threads.size()) / 2) * std::log(i));",
  "Reductions[i] = int((TP::RedMul / 100.0 + std::log(Threads.size()) / 2) * std::log(i));"),
] + ([] if baked else [("  Time.availableNodes = 0;\n", "  Time.availableNodes = 0;\n  Search::init();\n")]) + [
 ("delta = Value(10) + int(prev) * prev / 15799;", "delta = Value(TP::AspDelta) + int(prev) * prev / 15799;"),
 ("if (eval < alpha - 456 - 252 * depth * depth)", "if (eval < alpha - TP::RazorBase - TP::RazorQuad * depth * depth)"),
 ("(ss-1)->statScore / 306 >= beta", "(ss-1)->statScore / TP::FutStatDiv >= beta"),
 ("ss->staticEval >= beta - 21 * depth - improvement / 13 + 258", "ss->staticEval >= beta - TP::NmpDepthMul * depth - improvement / TP::NmpImpDiv + TP::NmpBase"),
 ("std::min(int(eval - beta) / 173, 6)", "std::min(int(eval - beta) / TP::NmpRDiv, 6)"),
 ("probCutBeta = beta + 168 - 61 * improving;", "probCutBeta = beta + TP::ProbCutMargin - TP::ProbCutImp * improving;"),
 ("ss->staticEval + 197 + 248 * lmrDepth", "ss->staticEval + TP::CapFutBase + TP::CapFutMul * lmrDepth"),
 ("Value(-205) * depth", "Value(-TP::CapSeeMul) * depth"),
 ("lmrDepth += history / 7011;", "lmrDepth += history / TP::HistDiv;"),
 ("ss->staticEval + 112 + 138 * lmrDepth <= alpha", "ss->staticEval + TP::QuietFutBase + TP::QuietFutMul * lmrDepth <= alpha"),
 ("futilityBase = bestValue + 200;", "futilityBase = bestValue + TP::QsFutBase;"),
])
edit("evaluate.cpp", [
 ('#include "uci.h"\n', '#include "uci.h"\n#include "tp.h"\n'),
 ("return TempoByUnits[std::min(units, 24)];", "(void)TempoByUnits;\n    return std::min(TP::TempoBase + std::min(units, 24) * TP::TempoSlope16 / 16, TP::TempoCap);"),
 ("    Score mobility[COLOR_NB] = { SCORE_ZERO, SCORE_ZERO };\n",
  "    Score mobility[COLOR_NB] = { SCORE_ZERO, SCORE_ZERO };\n    mutable int hangCnt[COLOR_NB] = { 0, 0 };\n    mutable int safePawnCnt[COLOR_NB] = { 0, 0 };\n"),
 ("        score += Hanging * popcount(weak & b);", "        hangCnt[Us] = popcount(weak & b);\n        score += Hanging * hangCnt[Us];"),
 ("    score += ThreatBySafePawn * popcount(b);", "    safePawnCnt[Us] = popcount(b);\n    score += ThreatBySafePawn * safePawnCnt[Us];"),
 ("    Score score = pos.psq_score() + me->imbalance();", "    Score score = pos.psq_score() + sc(me->imbalance(), TP::ImbMg, TP::ImbEg);"),
 ("    score += pe->pawn_score(WHITE) - pe->pawn_score(BLACK);", "    score += sc(pe->pawn_score(WHITE) - pe->pawn_score(BLACK), TP::PawnMg, TP::PawnEg);"),
 ("    score +=  pieces<WHITE, KNIGHT>() - pieces<BLACK, KNIGHT>()", "    score +=  sc(pieces<WHITE, KNIGHT>() - pieces<BLACK, KNIGHT>()"),
 ("            + pieces<WHITE, QUEEN >() - pieces<BLACK, QUEEN >();", "            + pieces<WHITE, QUEEN >() - pieces<BLACK, QUEEN >(), TP::PiecesMg, TP::PiecesEg);"),
 ("    score += mobility[WHITE] - mobility[BLACK];", "    score += sc(mobility[WHITE] - mobility[BLACK], TP::MobMg, TP::MobEg);"),
 ("    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();",
  "    score +=  sc(king<   WHITE>() - king<   BLACK>(), TP::KingMg, TP::KingEg)\n            + sc(passed< WHITE>() - passed< BLACK>(), TP::PassMg, TP::PassEg);"),
 ("    score +=  threats<WHITE>() - threats<BLACK>()\n            + space<  WHITE>() - space<  BLACK>();",
  "    score +=  sc(threats<WHITE>() - threats<BLACK>(), TP::ThrMg, TP::ThrEg)\n            + sc(space<  WHITE>() - space<  BLACK>(), TP::SpaceMg, 100);"),
 ("    v = (pos.side_to_move() == WHITE ? v : -v) + Value(SF19Tempo3254::side_to_move_tempo(pos));",
  "    v = (pos.side_to_move() == WHITE ? v : -v) + Value(SF19Tempo3254::side_to_move_tempo(pos));\n\n"
  "    // The side to move can cash in threats before the opponent reacts\n"
  "    v += TP::StmHang * hangCnt[pos.side_to_move()] + TP::StmPawnThreat * safePawnCnt[pos.side_to_move()];"),
 ("  v = v * (200 - pos.rule50_count()) / 214;", "  v = v * (TP::EvalScale - pos.rule50_count()) / 214;"),
 ("  // Evaluation class computes and stores attacks tables and other working data\n",
  "  // Scale an evaluation component (middlegame and endgame percent)\n  inline Score sc(Score s, int m, int e) {\n    return make_score(mg_value(s) * m / 100, eg_value(s) * e / 100);\n  }\n\n  // Evaluation class computes and stores attacks tables and other working data\n"),
])
if not baked:
  edit("tune.cpp", [('  std::cout << n << ","', '  if (false) std::cout << n << ","')])
if not baked:
  mk = open(f"{src}/Makefile").read()
  assert mk.count("tune.cpp") == 1
  open(f"{src}/Makefile", "w").write(mk.replace("tune.cpp", "tune.cpp tp.cpp"))
print("applied")
