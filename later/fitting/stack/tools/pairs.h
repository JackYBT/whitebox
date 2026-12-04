/*
  Piece-pair values (ANGLES-PAIRS-CLAUDE).

  Readable rule: a piece is worth a little more or less depending on where ONE other piece
  (friendly or enemy, of a given type) stands relative to it. Example: "a rook gains when a
  friendly rook stands on the same file (battery)", "a knight loses when an enemy pawn
  stands two squares in front of it". The compact table is in pairs_table.h; this file only
  expands it into a lookup Tab[pieceA][pieceB][relative offset] and sums it incrementally
  (the total is folded into Position::psq, updated when a piece is put, removed or moved).
*/
#ifndef PAIRS_H_INCLUDED
#define PAIRS_H_INCLUDED

#include <cstdint>
#include "bitboard.h"
#include "types.h"

namespace Stockfish::Pairs {

constexpr int NOFF = 225;  // relative offsets (dx, dy) in -7..7 x -7..7

extern Score   Tab[12][12 * NOFF];
extern uint8_t Off[SQUARE_NB][SQUARE_NB];
extern bool    Active;

void init();

inline int pidx(Piece pc) { return (pc & 7) - 1 + 6 * (pc >> 3); }

// Sum of pair values between piece pc on s and every piece in 'others'
inline Score sum(const Piece* board, Piece pc, Square s, Bitboard others) {
  const Score* row = Tab[pidx(pc)];
  const uint8_t* off = Off[s];
  Score r = SCORE_ZERO;
  while (others)
  {
      Square t = pop_lsb(others);
      r += row[pidx(board[t]) * NOFF + off[t]];
  }
  return r;
}

// Change of the pair sum when piece pc moves from 'from' to 'to'
inline Score move_delta(const Piece* board, Piece pc, Square from, Square to, Bitboard others) {
  const Score* row = Tab[pidx(pc)];
  const uint8_t* of = Off[from];
  const uint8_t* ot = Off[to];
  Score r = SCORE_ZERO;
  while (others)
  {
      Square t = pop_lsb(others);
      const Score* e = row + pidx(board[t]) * NOFF;
      r += e[ot[t]] - e[of[t]];
  }
  return r;
}

} // namespace Stockfish::Pairs

#endif // #ifndef PAIRS_H_INCLUDED
