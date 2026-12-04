// Relative-position buckets for piece-pair tables (shared by the fitter and the engine).
// adx = |file difference| (left-right mirrored), dy = rank difference seen from the owner's side
// (positive = the other piece stands in front of the owner's piece).
// Returns -1 if the pair is not used.
#ifndef PAIR_SCHEME
#define PAIR_SCHEME 0
#endif
constexpr int SchemeNB[5] = {7, 56, 120, 20, 7};

inline int pair_bucket(int scheme, int adx, int dy) {
  int ady = dy < 0 ? -dy : dy;
  int d = adx > ady ? adx : ady;               // king-move distance 1..7
  if (d == 0) return -1;
  switch (scheme) {
  case 0:  // distance only
  case 4:  // distance only, used with the "touching/near" family set
      return d - 1;
  case 1: {  // distance x line type
      int cls;
      if (adx == 0)                 cls = dy > 0 ? 0 : 1;   // same file, ahead / behind
      else if (dy == 0)             cls = 2;                // same rank
      else if (adx == ady)          cls = dy > 0 ? 3 : 4;   // same diagonal, ahead / behind
      else if (adx + ady == 3 && d == 2) cls = dy > 0 ? 5 : 6;   // knight jump, ahead / behind
      else                          cls = 7;                // anything else
      return (d - 1) * 8 + cls;
  }
  case 2:  // exact offset
      return adx * 15 + (dy + 7);
  case 3:  // exact offset inside the 5x5 box, distance ring outside
      if (adx <= 2 && ady <= 2) return adx * 5 + (dy + 2);
      return 15 + (d - 3);
  }
  return -1;
}
