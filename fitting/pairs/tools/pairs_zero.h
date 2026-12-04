// Empty pair table (base engine for fitting dumps)
namespace Stockfish::Pairs::Table {
constexpr int ScalePct = 100;
constexpr int NB = 1;
inline int bucket(int, int, int, int, int) { return -1; }
constexpr short PF[2][6][6][NB][2] = {};
}
