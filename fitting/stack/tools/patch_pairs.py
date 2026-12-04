"""Apply the piece-pair accumulator + pairdump command to a SF16-classical source tree (t_3254 or champion).

Usage: python3 tools/patch_pairs.py <src_dir> <pairs_table.h>
The pair values live in src/pairs_table.h (readable compact table); src/pairs.cpp expands them.
"""
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
table = Path(sys.argv[2])
TOOLS = Path(__file__).resolve().parent


def sub(path, old, new, count=1):
    p = src / path
    t = p.read_text()
    n = t.count(old)
    assert n == count, f"{path}: anchor found {n}x (want {count}): {old[:60]!r}"
    p.write_text(t.replace(old, new))


shutil.copy(TOOLS / "pairs.h", src / "pairs.h")
shutil.copy(TOOLS / "pairs.cpp", src / "pairs.cpp")
shutil.copy(table, src / "pairs_table.h")

sub("Makefile", "pawns.cpp position.cpp psqt.cpp", "pawns.cpp position.cpp psqt.cpp pairs.cpp")
sub("main.cpp", "  PSQT::init();\n", "  PSQT::init();\n  Pairs::init();\n")
sub("main.cpp", '#include "position.h"\n', '#include "position.h"\n#include "pairs.h"\n')

# position.h
sub("position.h", '#include "psqt.h"\n', '#include "psqt.h"\n#include "pairs.h"\n')
sub("position.h", "  StateInfo* previous;\n", "  StateInfo* previous;\n  Score      psqSaved;   // psq before this move (pairs: undo restores it)\n")
sub("position.h", "  Score psq;\n", "  Score psq;\n  bool undoing = false;\n  Bitboard pair_partners(Piece pc) const {\n    return type_of(pc) == PAWN ? byTypeBB[ALL_PIECES] & ~byTypeBB[PAWN] : byTypeBB[ALL_PIECES];\n  }\n")
sub("position.h", "inline void Position::put_piece(Piece pc, Square s) {\n\n  board[s] = pc;\n",
    "inline void Position::put_piece(Piece pc, Square s) {\n\n  if (Pairs::Active && !undoing)\n      psq += Pairs::sum(board, pc, s, pair_partners(pc));\n  board[s] = pc;\n")
sub("position.h", "  pieceCount[pc]--;\n  pieceCount[make_piece(color_of(pc), ALL_PIECES)]--;\n  psq -= PSQT::psq[pc][s];\n",
    "  pieceCount[pc]--;\n  pieceCount[make_piece(color_of(pc), ALL_PIECES)]--;\n  psq -= PSQT::psq[pc][s];\n  if (Pairs::Active && !undoing)\n      psq -= Pairs::sum(board, pc, s, pair_partners(pc));\n")
sub("position.h", "  board[from] = NO_PIECE;\n  board[to] = pc;\n",
    "  board[from] = NO_PIECE;\n  board[to] = pc;\n  if (Pairs::Active && !undoing)\n      psq += Pairs::move_delta(board, pc, from, to, pair_partners(pc) & ~square_bb(to));\n")

# position.cpp: save psq in do_move, restore in undo_move
p = src / "position.cpp"
t = p.read_text()
i_do = t.index("void Position::do_move(Move m, StateInfo& newSt, bool givesCheck) {")
j = t.index("  st = &newSt;\n", i_do)
t = t[:j] + "  st = &newSt;\n  st->psqSaved = psq;\n" + t[j + len("  st = &newSt;\n"):]
i_un = t.index("void Position::undo_move(Move m) {")
j = t.index("  sideToMove = ~sideToMove;\n", i_un)
t = t[:j] + "  undoing = true;\n" + t[j:]
k = t.index("  st = st->previous;\n", i_un)
t = t[:k] + "  psq = st->psqSaved;\n  undoing = false;\n" + t[k:]
p.write_text(t)

# evaluate: dump hooks
sub("evaluate.h", "namespace Eval {\n", "namespace Eval {\n\n  extern bool DumpMode;\n  extern int DumpPhase, DumpSF;\n")
sub("evaluate.cpp", "    v = (v / 16) * 16;\n", "    if (!Eval::DumpMode)\n        v = (v / 16) * 16;\n")
sub("evaluate.cpp", "    // Interpolate between the middlegame and (scaled by 'sf') endgame score\n",
    "    if (Eval::DumpMode) { Eval::DumpPhase = int(me->game_phase()); Eval::DumpSF = sf; }\n\n    // Interpolate between the middlegame and (scaled by 'sf') endgame score\n")
sub("evaluate.cpp", "Value Eval::evaluate(const Position& pos) {\n", "bool Eval::DumpMode = false;\nint Eval::DumpPhase = -1, Eval::DumpSF = 64;\n\nValue Eval::evaluate(const Position& pos) {\n")

# uci: pairdump command
sub("uci.cpp", "#include <cassert>\n", "#include <cassert>\n#include <fstream>\n")
sub("uci.cpp", "void UCI::loop(int argc, char* argv[]) {\n", (TOOLS / "pairdump.inc").read_text() + "\nvoid UCI::loop(int argc, char* argv[]) {\n")
sub("uci.cpp", '      else if (token == "d")        sync_cout << pos << sync_endl;\n',
    '      else if (token == "d")        sync_cout << pos << sync_endl;\n      else if (token == "pairdump") { std::string a, b; is >> a >> b; pairdump(a, b); }\n')
print("patched", src)
