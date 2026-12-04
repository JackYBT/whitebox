// Fit piece-pair tables to Stockfish 19 (black-box static eval labels) on top of a base engine eval.
// clang++ -O3 -std=c++17 -pthread tools/fit_pairs.cpp -o bin/fit_pairs
//
// fit_pairs SCHEME FAM L2 ITERS OUT_PREFIX CORPUS1[,CORPUS2...] BASE
//   CORPUS = prefix with files: .fens, _meta.tsv, _sf19.bin (16 x int32), and <prefix>_<BASE>_dump.bin (6 x float32)
//   Model (white point of view, SF16 internal units):
//     pred = vbase + a * sum(sign * w_mg[f]) + b * sum(sign * w_eg[f])
//     a = phase/128 * (200-r50)/214, b = (1-phase/128) * sf/64 * (200-r50)/214
//   Loss: cross-entropy between sigmoid(k16(ph) * pred) and sigmoid(k19(ph) * SF19 symmetric eval)
//   (Gemini's phase-calibrated "pquiet" slopes), plus L2 on weights. Val = meta is_val==1 (split by game).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "buckets.h"

static int SCHEME = 0, FAM = 0, NB = 7;

static bool used(int kind, int ta, int tb) {
  if (ta == 0 && tb == 0) return false;                 // pawn-pawn: not this study (champion has pawn pairs)
  if (kind == 0 && ta == 5 && tb == 5) return false;
  if (kind == 1 && ta == tb) return false;              // same-type enemy pairs cancel by symmetry
  switch (FAM) {
  case 1: return ta != 5 && tb != 5;                    // no king involved
  case 2: return ta != 0 && tb != 0;                    // pieces (incl. king) only, no pawns
  case 3: return (ta == 0) != (tb == 0) && ta != 5 && tb != 5;   // piece vs pawn only
  case 4: return ta != 0 && tb != 0 && ta != 5 && tb != 5;      // N,B,R,Q vs N,B,R,Q only
  case 5: return (ta == 5) != (tb == 5);                        // pairs with exactly one king
  }
  return true;
}

static int feat_id(int kind, int ta, int tb, int b) { return ((kind * 6 + ta) * 6 + tb) * NB + b; }

struct Pc { int8_t c, t, f, r; };

static int parse(const std::string& fen, Pc* out) {
  int n = 0, r = 7, f = 0;
  for (char ch : fen) {
    if (ch == ' ') break;
    if (ch == '/') { r--; f = 0; continue; }
    if (ch >= '1' && ch <= '8') { f += ch - '0'; continue; }
    int c = (ch >= 'A' && ch <= 'Z') ? 0 : 1;
    char lo = c ? ch : char(ch - 'A' + 'a');
    int t = lo == 'p' ? 0 : lo == 'n' ? 1 : lo == 'b' ? 2 : lo == 'r' ? 3 : lo == 'q' ? 4 : 5;
    out[n++] = {int8_t(c), int8_t(t), int8_t(f), int8_t(r)};
    f++;
  }
  return n;
}

// Features: ordered (owner piece A, other piece B); value counted for A's owner.
static void features(const std::string& fen, std::vector<int32_t>& out) {
  Pc p[40];
  int n = parse(fen, p);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      int kind = p[i].c == p[j].c ? 0 : 1;
      if (!used(kind, p[i].t, p[j].t)) continue;
      int adx = std::abs(p[j].f - p[i].f);
      int dy = p[i].c == 0 ? p[j].r - p[i].r : p[i].r - p[j].r;
      int b = pair_bucket(SCHEME, adx, dy);
      if (b < 0) continue;
      int id = feat_id(kind, p[i].t, p[j].t, b);
      out.push_back(p[i].c == 0 ? (id << 1) : ((id << 1) | 1));
    }
}

struct Row { float vb, a, b, k16, y, w; uint32_t off, cnt; uint8_t val; };

int main(int argc, char** argv) {
  if (argc < 8) { std::fprintf(stderr, "usage: fit_pairs SCHEME FAM L2 ITERS OUT CORPORA BASE\n"); return 1; }
  SCHEME = std::atoi(argv[1]); FAM = std::atoi(argv[2]); NB = SchemeNB[SCHEME];
  double l2 = std::atof(argv[3]);
  int iters = std::atoi(argv[4]);
  std::string out = argv[5], corpora = argv[6], base = argv[7];
  const int D = 2 * 6 * 6 * NB;

  std::vector<Row> rows;
  std::vector<int32_t> feats;
  std::stringstream cs(corpora);
  std::string prefix;
  while (std::getline(cs, prefix, ',')) {
    std::ifstream ff(prefix + ".fens"), mf(prefix + "_meta.tsv");
    std::ifstream f19(prefix + "_sf19.bin", std::ios::binary), fd(prefix + "_" + base + "_dump.bin", std::ios::binary);
    if (!ff || !mf || !f19 || !fd) { std::fprintf(stderr, "missing corpus files for %s\n", prefix.c_str()); return 1; }
    std::string line, meta;
    std::getline(mf, meta);
    size_t n0 = rows.size(), kept = 0;
    while (std::getline(ff, line)) {
      if (line.empty()) continue;
      std::getline(mf, meta);
      int32_t r19[16]; float d[6];
      f19.read(reinterpret_cast<char*>(r19), sizeof r19);
      fd.read(reinterpret_cast<char*>(d), sizeof d);
      if (d[0] != 1.0f || r19[4] < 0 || r19[8] != 1) continue;
      std::istringstream ms(meta);
      long idx; unsigned long gh; int isval; ms >> idx >> gh >> isval;
      bool white = line.find(" w ") != std::string::npos;
      double v19 = (white ? 1.0 : -1.0) * 0.5 * (double(r19[3]) - double(r19[12]));
      double ph = d[2] / 128.0, r50 = (200.0 - d[4]) / 214.0;
      double k16 = 0.0044 - 0.0026 * ph, k19 = 0.0033 - 0.0013 * ph;
      Row r{};
      r.vb = d[1]; r.a = float(ph * r50); r.b = float((1 - ph) * d[3] / 64.0 * r50);
      r.k16 = float(k16); r.y = float(1.0 / (1.0 + std::exp(-std::clamp(k19 * v19, -20.0, 20.0))));
      r.w = 1.0f; r.val = uint8_t(isval);
      r.off = uint32_t(feats.size());
      features(line, feats);
      r.cnt = uint32_t(feats.size() - r.off);
      rows.push_back(r);
      kept++;
    }
    std::fprintf(stderr, "%s: kept %zu (from row %zu)\n", prefix.c_str(), kept, n0);
  }
  size_t N = rows.size(), ntr = 0;
  for (auto& r : rows) ntr += !r.val;
  std::fprintf(stderr, "N=%zu train=%zu val=%zu feats=%zu D=%d\n", N, ntr, N - ntr, feats.size(), D);

  std::vector<double> w(2 * D, 0.0), m(2 * D, 0.0), v(2 * D, 0.0);
  std::vector<uint32_t> fcount(D, 0);
  for (auto& r : rows) if (!r.val) for (uint32_t k = 0; k < r.cnt; ++k) fcount[feats[r.off + k] >> 1]++;
  const int T = std::getenv("FIT_THREADS") ? std::atoi(std::getenv("FIT_THREADS")) : 3;

  auto pass = [&](bool grad, std::vector<double>& g, double& loss_tr, double& loss_val, double& base_tr, double& base_val) {
    std::vector<std::vector<double>> gs(T, std::vector<double>(grad ? 2 * D : 0, 0.0));
    std::vector<double> lt(T, 0), lv(T, 0), bt(T, 0), bv(T, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t)
      th.emplace_back([&, t]() {
        for (size_t i = t; i < N; i += T) {
          const Row& r = rows[i];
          double smg = 0, seg = 0;
          for (uint32_t k = 0; k < r.cnt; ++k) {
            int32_t e = feats[r.off + k];
            double s = (e & 1) ? -1.0 : 1.0;
            int f = e >> 1;
            smg += s * w[f]; seg += s * w[D + f];
          }
          double pred = r.vb + r.a * smg + r.b * seg;
          double z = r.k16 * pred, z0 = r.k16 * r.vb;
          double p = 1.0 / (1.0 + std::exp(-z)), p0 = 1.0 / (1.0 + std::exp(-z0));
          auto ce = [&](double q) { q = std::clamp(q, 1e-9, 1 - 1e-9); return -(r.y * std::log(q) + (1 - r.y) * std::log(1 - q)) + (r.y > 0 && r.y < 1 ? (r.y * std::log(r.y) + (1 - r.y) * std::log(1 - r.y)) : 0.0); };
          if (r.val) { lv[t] += ce(p); bv[t] += ce(p0); continue; }
          lt[t] += ce(p); bt[t] += ce(p0);
          if (!grad) continue;
          double gz = (p - r.y) * r.k16;
          for (uint32_t k = 0; k < r.cnt; ++k) {
            int32_t e = feats[r.off + k];
            double s = (e & 1) ? -1.0 : 1.0;
            int f = e >> 1;
            gs[t][f] += gz * s * r.a; gs[t][D + f] += gz * s * r.b;
          }
        }
      });
    for (auto& x : th) x.join();
    size_t nval = N - ntr;
    loss_tr = 0; loss_val = 0; base_tr = 0; base_val = 0;
    for (int t = 0; t < T; ++t) { loss_tr += lt[t]; loss_val += lv[t]; base_tr += bt[t]; base_val += bv[t]; }
    loss_tr /= ntr; base_tr /= ntr; loss_val /= std::max<size_t>(1, nval); base_val /= std::max<size_t>(1, nval);
    if (grad) {
      g.assign(2 * D, 0.0);
      for (int t = 0; t < T; ++t) for (int k = 0; k < 2 * D; ++k) g[k] += gs[t][k];
      for (int k = 0; k < 2 * D; ++k) g[k] = g[k] / ntr + 2 * l2 * w[k];
    }
  };

  std::vector<double> g;
  double ltr, lval, btr, bval;
  const double lr = 1.0, b1 = 0.9, b2 = 0.999;
  for (int it = 1; it <= iters; ++it) {
    pass(true, g, ltr, lval, btr, bval);
    for (int k = 0; k < 2 * D; ++k) {
      m[k] = b1 * m[k] + (1 - b1) * g[k];
      v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k];
      double mh = m[k] / (1 - std::pow(b1, it)), vh = v[k] / (1 - std::pow(b2, it));
      w[k] -= lr * mh / (std::sqrt(vh) + 1e-12);
    }
    if (it == 1 || it % 25 == 0 || it == iters)
      std::fprintf(stderr, "it %d train KL %.6f (base %.6f) val KL %.6f (base %.6f) gain %.2f%%\n", it, ltr, btr, lval, bval, 100 * (bval - lval) / bval);
  }
  pass(false, g, ltr, lval, btr, bval);
  std::printf("RESULT scheme=%d fam=%d l2=%g iters=%d D=%d nonzero=%d train_KL=%.6f base_train=%.6f val_KL=%.6f base_val=%.6f val_gain_pct=%.3f\n",
              SCHEME, FAM, l2, iters, D, int(std::count_if(fcount.begin(), fcount.end(), [](uint32_t c) { return c > 0; })),
              ltr, btr, lval, bval, 100 * (bval - lval) / bval);

  // Write the readable table header
  std::ofstream h(out + ".h");
  h << "// Piece-pair table fitted to Stockfish 19 static evals (ANGLES-PAIRS-CLAUDE)\n";
  h << "// scheme=" << SCHEME << " fam=" << FAM << " l2=" << l2 << " iters=" << iters << " base=" << base << " corpora=" << corpora << "\n";
  h << "// PF[kind 0=friendly 1=enemy][owner type P,N,B,R,Q,K][other type][bucket] = {mg, eg} internal units (208 = one pawn eg)\n";
  h << "namespace Stockfish::Pairs::Table {\n";
  h << "#ifndef PAIRS_SCALE_PCT\n#define PAIRS_SCALE_PCT 100\n#endif\n";
  h << "constexpr int ScalePct = PAIRS_SCALE_PCT;\n";
  h << "constexpr int NB = " << NB << ";\n";
  std::ifstream bh("tools/buckets.h");
  std::string bl;
  while (std::getline(bh, bl)) if (bl.rfind("#", 0) != 0 && bl.rfind("//", 0) != 0) h << bl << "\n";
  h << "constexpr bool Used[2][6][6] = {";
  for (int k = 0; k < 2; ++k) { h << "{"; for (int a = 0; a < 6; ++a) { h << "{"; for (int b = 0; b < 6; ++b) h << (used(k, a, b) ? "1" : "0") << (b < 5 ? "," : ""); h << "}" << (a < 5 ? "," : ""); } h << "}" << (k < 1 ? "," : ""); }
  h << "};\n";
  h << "inline int bucket(int kind, int ta, int tb, int adx, int dy) { return Used[kind][ta][tb] ? pair_bucket(" << SCHEME << ", adx, dy) : -1; }\n";
  h << "constexpr short PF[2][6][6][NB][2] = {\n";
  int nz = 0;
  for (int k = 0; k < 2; ++k) {
    h << " {\n";
    for (int a = 0; a < 6; ++a) {
      h << "  {\n";
      for (int b = 0; b < 6; ++b) {
        h << "   {";
        for (int q = 0; q < NB; ++q) {
          int f = feat_id(k, a, b, q);
          int mg = int(std::lround(w[f])), eg = int(std::lround(w[D + f]));
          nz += (mg != 0) + (eg != 0);
          h << "{" << mg << "," << eg << "}" << (q < NB - 1 ? "," : "");
        }
        h << "}" << (b < 5 ? "," : "") << "\n";
      }
      h << "  }" << (a < 5 ? "," : "") << "\n";
    }
    h << " }" << (k < 1 ? "," : "") << "\n";
  }
  h << "};\n} // namespace Stockfish::Pairs::Table\n";
  std::printf("nonzero_values=%d\n", nz);
  // raw weights for analysis
  std::ofstream wb(out + ".w", std::ios::binary);
  wb.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(double));
  std::ofstream cb(out + ".cnt", std::ios::binary);
  cb.write(reinterpret_cast<const char*>(fcount.data()), fcount.size() * sizeof(uint32_t));
  return 0;
}
