// Expands the compact readable pair table (pairs_table.h) into the engine lookup.
#include <cstdlib>
#include "pairs.h"
#include "pairs_table.h"

namespace Stockfish::Pairs {

Score   Tab[12][12 * NOFF];
uint8_t Off[SQUARE_NB][SQUARE_NB];
bool    Active = false;

// Value for the owner of piece type ta (0=P..5=K) of having a piece of type tb
// (friendly if kind==0, enemy if kind==1) at offset (adx, dy) seen from the owner's side
static int value(int kind, int ta, int tb, int adx, int dy, int phase) {
  int b = Table::bucket(kind, ta, tb, adx, dy);
  return b < 0 ? 0 : Table::PF[kind][ta][tb][b][phase];
}

void init() {
  for (int s = 0; s < 64; ++s)
      for (int t = 0; t < 64; ++t)
          Off[s][t] = uint8_t(((t >> 3) - (s >> 3) + 7) * 15 + ((t & 7) - (s & 7) + 7));

  Active = false;
  for (int a = 0; a < 12; ++a)
      for (int b = 0; b < 12; ++b)
          for (int dy = -7; dy <= 7; ++dy)
              for (int dx = -7; dx <= 7; ++dx)
              {
                  int ta = a % 6, ca = a / 6, tb = b % 6, cb = b / 6;
                  int mg = 0, eg = 0;
                  bool skip = (dx == 0 && dy == 0) || (ta == 0 && tb == 0) || (ta == 5 && tb == 5 && ca == cb);
                  if (!skip)
                  {
                      int kind = ca == cb ? 0 : 1;
                      int adx = std::abs(dx);
                      int dyA = ca == 0 ? dy : -dy;   // B seen from A's owner
                      int dyB = cb == 0 ? -dy : dy;   // A seen from B's owner
                      int sa = ca == 0 ? 1 : -1, sb = cb == 0 ? 1 : -1;
                      for (int ph = 0; ph < 2; ++ph)
                      {
                          int v = sa * value(kind, ta, tb, adx, dyA, ph) + sb * value(kind, tb, ta, adx, dyB, ph);
                          v = v * Table::ScalePct / 100;
                          (ph == 0 ? mg : eg) = v;
                      }
                  }
                  Tab[a][b * NOFF + (dy + 7) * 15 + (dx + 7)] = make_score(mg, eg);
                  Active |= (mg != 0 || eg != 0);
              }
}

} // namespace Stockfish::Pairs
