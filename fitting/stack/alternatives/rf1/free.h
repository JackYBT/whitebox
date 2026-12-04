// Zero-cost SF19 correction. Material is one number per piece-pair (91 pairs,
// middlegame and endgame: 182 numbers), the same shape as Stockfish's imbalance
// table, cached in the material hash. Placement is a piece-square table
// (6 piece types x 64 squares x middlegame/endgame: 768 numbers), or the rank
// and file summary of that table expanded back into the same squares. Both are
// added where Stockfish already stores material and piece-square scores, so a
// node does not do extra work. DOSE is already multiplied into the numbers.
#pragma once
#include <cmath>
#include "position.h"
#include "free_w.h"
namespace Stockfish { namespace Free {
inline Score material(const Position& pos) {
  double k[2][13];
  for (Color c : {WHITE, BLACK}) {
      Color o = ~c; double* x = k[c];
      int cnt[2][6];
      for (Color cc : {c, o}) {
          int* q = cnt[cc == c ? 0 : 1];
          q[0] = pos.count<PAWN>(cc); q[1] = pos.count<KNIGHT>(cc); q[2] = pos.count<BISHOP>(cc);
          q[3] = pos.count<ROOK>(cc); q[4] = pos.count<QUEEN>(cc); q[5] = pos.count<BISHOP>(cc) >= 2;
      }
      for (int i = 0; i < 6; ++i) x[i] = cnt[0][i], x[6 + i] = cnt[1][i];
      x[12] = 1;
  }
  double mg = 0, eg = 0; int idx = 0;
  for (int i = 0; i < 13; ++i)
      for (int j = i; j < 13; ++j, ++idx) {
          double f = k[WHITE][i] * k[WHITE][j] - k[BLACK][i] * k[BLACK][j];
          mg += FreeW::MAT[idx][0] * f; eg += FreeW::MAT[idx][1] * f;
      }
  return make_score(int(std::lround(mg)), int(std::lround(eg)));
}
inline Score psq(PieceType pt, Square s) {
  int i = (int(pt) - 1) * 64 + int(s);
  return make_score(int(std::lround(FreeW::PSQ[i][0])), int(std::lround(FreeW::PSQ[i][1])));
}
}}
