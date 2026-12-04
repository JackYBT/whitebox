// fitkz: fit king-zone piece-square tables (own + enemy pieces, seen from each king, board mirrored to the
// king's side) to Stockfish 19 static evaluations. Values come ONLY from SF19 outputs on positions; the zone
// map (which king squares share a table) comes from tools/zones.py (structure read from the net, no numbers).
//
// Build: clang++ -O3 -std=c++17 -pthread tools/fitkz.cpp -o tools/fitkz
// Usage: fitkz CORPUS_PREFIX ZONEMAP OUT L2 EPOCHS [GROUPS] [MAXN]
//   ZONEMAP: 32 ints (king bucket kb=(7-r)*4+(7-f), f in e..h after mirroring) -> zone id
//   GROUPS bitmask: 1 = king-zone tables, 2 = enemy-queen split (zone tables x enemy queen on/off),
//                   4 = pawn pairs on neighbouring files (PP_3Wide family)
// Target ("pquiet"): SF19 symmetric static eval (tempo removed), phase-calibrated WDL slopes.
#include <algorithm>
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

static constexpr double K_SF19 = 0.00270;
static constexpr int PLANES = 11;           // OwnP OppP OwnN OppN OwnB OppB OwnR OppR OwnQ OppQ OppK
static constexpr int ZSIZE = PLANES * 64;   // per zone
static constexpr int PP_SIZE = 2 * 2 * 8 * 8; // pawn pairs: (enemy?) x (df 0/1) x base rank x dr+... see pp_index

struct Feat { int32_t idx; float val; };

struct Sample {
    std::vector<Feat> f;
    float v16;      // SF16 classical white POV, no tempo
    float w_mg, w_eg;
    float target;   // WDL target
    float k_use;
    float wt;
    uint8_t is_val;
};

static int zonemap[32];
static int NZ = 0;
static int groups = 1;
static int D = 0;          // parameters per mg/eg
static int OFF_PP = 0;
static int OFF_KB = 0;   // king box: [enemy queen on][plane][dy -1..3][dx -2..2], own king on its first two ranks

static int kbucket(int ksq_oriented) { // ksq already rank-oriented for the perspective
    int r = ksq_oriented >> 3, f = ksq_oriented & 7;
    if (f < 4) f = 7 - f;
    return (7 - r) * 4 + (7 - f);
}

// pawn-pair index: base pawn (own, oriented rank rb 1..6), partner pawn on same or adjacent file within 3 files,
// partner type enemy/own, |df| in {0,1}, dr in -3..+3 (oriented). Index fits in 2*2*7*7.
static int pp_index(int enemy, int adf, int rb, int dr) {
    return ((enemy * 2 + adf) * 7 + (rb - 1)) * 7 + (dr + 3);
}

static bool parse(const std::string& fen, int board[64], int& stm) {
    std::istringstream is(fen);
    std::string b, s;
    is >> b >> s;
    for (int i = 0; i < 64; ++i) board[i] = -1;
    int r = 7, f = 0;
    for (char c : b) {
        if (c == '/') { r--; f = 0; continue; }
        if (c >= '1' && c <= '8') { f += c - '0'; continue; }
        const char* P = "PNBRQKpnbrqk";
        const char* p = std::strchr(P, c);
        if (!p || r < 0 || f > 7) return false;
        board[r * 8 + f] = int(p - P);
        f++;
    }
    stm = (s == "b") ? 1 : 0;
    return true;
}

static void features(const int board[64], std::vector<Feat>& out) {
    out.clear();
    int ksq[2] = {-1, -1};
    bool hasQ[2] = {false, false};
    for (int s = 0; s < 64; ++s) {
        if (board[s] == 5) ksq[0] = s;
        if (board[s] == 11) ksq[1] = s;
        if (board[s] == 4) hasQ[0] = true;
        if (board[s] == 10) hasQ[1] = true;
    }
    if (groups & 1) {
        for (int c = 0; c < 2; ++c) {
            int ko = c ? (ksq[c] ^ 56) : ksq[c];
            int mir = ((ko & 7) < 4) ? 7 : 0;
            int z = zonemap[kbucket(ko)];
            if (groups & 2) z = z * 2 + (hasQ[1 - c] ? 1 : 0);
            float sg = c ? -1.f : 1.f;
            for (int s = 0; s < 64; ++s) {
                int p = board[s];
                if (p < 0) continue;
                int col = p / 6, pt = p % 6;
                if (pt == 5 && col == c) continue;
                int plane = (pt == 5) ? 10 : pt * 2 + (col != c ? 1 : 0);
                int os = (c ? (s ^ 56) : s) ^ mir;
                out.push_back({z * ZSIZE + plane * 64 + os, sg});
            }
        }
    }
    if (groups & 8) {
        for (int c = 0; c < 2; ++c) {
            int ko = c ? (ksq[c] ^ 56) : ksq[c];
            if ((ko >> 3) > 1) continue;
            int mir = ((ko & 7) < 4) ? 7 : 0;
            int kf = (ko & 7) ^ mir, kr = ko >> 3;
            int q = hasQ[1 - c] ? 1 : 0;
            float sg = c ? -1.f : 1.f;
            for (int s = 0; s < 64; ++s) {
                int p = board[s];
                if (p < 0) continue;
                int col = p / 6, pt = p % 6;
                if (pt == 5 && col == c) continue;
                int plane = (pt == 5) ? 10 : pt * 2 + (col != c ? 1 : 0);
                int os = (c ? (s ^ 56) : s) ^ mir;
                int dx = (os & 7) - kf, dy = (os >> 3) - kr;
                if (dx < -2 || dx > 2 || dy < -1 || dy > 3) continue;
                out.push_back({OFF_KB + ((q * PLANES + plane) * 5 + (dy + 1)) * 5 + (dx + 2), sg});
            }
        }
    }
    if (groups & 4) {
        for (int c = 0; c < 2; ++c) {
            float sg = c ? -1.f : 1.f;
            for (int s = 0; s < 64; ++s) {
                if (board[s] != (c ? 6 : 0)) continue;
                int os = c ? (s ^ 56) : s;
                int rb = os >> 3, fb = os & 7;
                for (int t = 0; t < 64; ++t) {
                    int q = board[t];
                    if (t == s || (q != 0 && q != 6)) continue;
                    int ot = c ? (t ^ 56) : t;
                    int df = (ot & 7) - fb, dr = (ot >> 3) - rb;
                    if (std::abs(df) > 1 || std::abs(dr) > 3) continue;
                    int enemy = ((q == 6) != (c == 1)) ? 1 : 0;
                    if (!enemy && df < 0) continue;              // count each own pair once per direction
                    if (!enemy && df == 0 && dr < 0) continue;
                    out.push_back({OFF_PP + pp_index(enemy, std::abs(df), rb, dr), sg});
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage\n"); return 1; }
    std::string pre_all = argv[1];
    {
        std::ifstream zf(argv[2]);
        for (int i = 0; i < 32; ++i) { zf >> zonemap[i]; NZ = std::max(NZ, zonemap[i] + 1); }
    }
    std::string outp = argv[3];
    double l2 = std::atof(argv[4]);
    int epochs = std::atoi(argv[5]);
    groups = argc > 6 ? std::atoi(argv[6]) : 1;
    size_t maxn = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : (size_t)-1;
    int nzt = (groups & 2) ? NZ * 2 : NZ;
    OFF_PP = (groups & 1) ? nzt * ZSIZE : 0;
    OFF_KB = OFF_PP + ((groups & 4) ? 2 * 2 * 7 * 7 : 0);
    D = OFF_KB + ((groups & 8) ? 2 * PLANES * 25 : 0);

    std::vector<Sample> data;
    size_t n = 0;
    std::vector<std::string> pres;
    { std::stringstream ps(pre_all); std::string x; while (std::getline(ps, x, ',')) pres.push_back(x); }
    for (const std::string& pre : pres) {
        std::ifstream ff(pre + ".fens"), mf(pre + "_meta.tsv");
        std::ifstream f16(pre + "_sf16.bin", std::ios::binary), f19(pre + "_sf19.bin", std::ios::binary);
        std::string line;
        std::getline(mf, line);
        // optional: base engine eval from a dump (6 x float32: valid, eval white POV no tempo, phase, sf, r50, -)
        const char* bd = std::getenv("BASEDUMP");
        std::ifstream fbd;
        if (bd) fbd.open(bd, std::ios::binary);
        float dmp[6];
        std::vector<int32_t> r16(56), r19(16);
        int board[64], stm;
        while (std::getline(ff, line) && n < maxn) {
            std::string ml;
            std::getline(mf, ml);
            f16.read((char*)r16.data(), 56 * 4);
            f19.read((char*)r19.data(), 16 * 4);
            if (!f16 || !f19) break;
            if (bd) { fbd.read((char*)dmp, sizeof dmp); if (!fbd) break; }
            n++;
            if (bd && dmp[0] != 1.0f) continue;
            if (r16[54] != 0 || r16[49] != 0 || r19[4] < 0 || r19[8] != 1) continue;
            std::istringstream iss(ml);
            int idx_m, is_val, ply, sq, u, q;
            unsigned long long gh;
            double rw;
            iss >> idx_m >> gh >> is_val >> rw >> ply >> sq >> u >> q;
            if (!parse(line, board, stm)) continue;
            Sample s;
            float sign = (r16[47] == 0) ? 1.f : -1.f;
            s.v16 = sign * float(r16[52]);
            if (bd) s.v16 = dmp[1];
            if (std::abs(s.v16) > 2500) continue;
            float r50f = float(200 - r16[48]) / 214.f;
            float ph = float(r16[37]) / 128.f, sf = float(r16[36]) / 64.f;
            s.w_mg = ph * r50f;
            s.w_eg = (1.f - ph) * sf * r50f;
            double v19 = sign * 0.5 * (double(r19[3]) - double(r19[12]));
            if (std::getenv("TARGET") && std::string(std::getenv("TARGET")) == "actual") {
                // SF19's eval for the side actually to move minus SF19's average tempo at this material (u units):
                // no side-flipped (phantom) position enters the target.
                double tempo = std::clamp(3.3 * (double(u) - 2.0), 4.0, 66.0);
                v19 = sign * (double(r19[3]) - tempo);
            }
            double tmp = 0.5 * (double(r19[3]) + double(r19[12]));
            double phl = std::clamp(double(u) / 24.0, 0.0, 1.0);
            double k19 = 0.00330 - 0.00130 * phl;
            s.k_use = float(0.00440 - 0.00260 * phl);
            s.target = float(1.0 / (1.0 + std::exp(-std::clamp(k19 * v19, -20.0, 20.0))));
            s.wt = (std::abs(tmp) <= 150.0 ? 1.f : 0.25f) * (std::abs(s.v16) <= 350.f ? 1.5f : 1.f);
            s.is_val = (uint8_t)is_val;
            features(board, s.f);
            data.push_back(std::move(s));
        }
}
    std::fprintf(stderr, "read %zu rows, kept %zu, D=%d (NZ=%d groups=%d)\n", n, data.size(), D, NZ, groups);

    // occupancy counts on train rows (for zero-mean projection and reporting)
    std::vector<double> cnt(D, 0.0);
    for (auto& s : data) if (!s.is_val) for (auto& e : s.f) cnt[e.idx] += 1.0;

    std::vector<double> wm(D, 0.0), we(D, 0.0), mm(D, 0), vm(D, 0), me(D, 0), ve(D, 0);
    const int NT = 4;
    auto loss_eval = [&](bool val, double& loss, double& base) {
        double L = 0, B = 0, W = 0;
        for (auto& s : data) {
            if (s.is_val != val) continue;
            double dm = 0, de = 0;
            for (auto& e : s.f) { dm += wm[e.idx] * e.val; de += we[e.idx] * e.val; }
            double v = s.v16 + s.w_mg * dm + s.w_eg * de;
            auto ce = [&](double x) {
                double p = 1.0 / (1.0 + std::exp(-std::clamp(s.k_use * x, -20.0, 20.0)));
                p = std::clamp(p, 1e-9, 1 - 1e-9);
                double t = s.target;
                double tt = std::clamp(t, 1e-9, 1 - 1e-9);
                return -(t * std::log(p) + (1 - t) * std::log(1 - p)) + (t * std::log(tt) + (1 - t) * std::log(1 - tt));
            };
            L += s.wt * ce(v);
            B += s.wt * ce(s.v16);
            W += s.wt;
        }
        loss = L / W; base = B / W;
    };
    if (const char* ini = std::getenv("INIT")) {
        std::ifstream fi(ini); std::string hl; std::getline(fi, hl);
        int d; double a, b, c;
        while (fi >> d >> a >> b >> c) if (d < D) { wm[d] = a; we[d] = b; }
    }
    if (epochs == 0) {
        double lt, bt, lv, bv;
        loss_eval(false, lt, bt); loss_eval(true, lv, bv);
        std::fprintf(stderr, "eval train KL %.6f (base %.6f, gain %.1f%%) val KL %.6f (base %.6f, gain %.1f%%)\n", lt, bt, 100 * (1 - lt / bt), lv, bv, 100 * (1 - lv / bv));
        return 0;
    }
    std::vector<size_t> tr;
    for (size_t i = 0; i < data.size(); ++i) if (!data[i].is_val) tr.push_back(i);
    const size_t BS = 16384;
    size_t steps_per_epoch = (tr.size() + BS - 1) / BS;
    size_t total = steps_per_epoch * epochs, step = 0;
    double lr0 = 2.0;
    std::vector<std::vector<double>> gm(NT, std::vector<double>(D)), ge(NT, std::vector<double>(D));
    uint64_t rs = 12345;
    for (int ep = 0; ep < epochs; ++ep) {
        for (size_t i = tr.size() - 1; i > 0; --i) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; std::swap(tr[i], tr[rs % (i + 1)]); }
        for (size_t b0 = 0; b0 < tr.size(); b0 += BS) {
            size_t b1 = std::min(tr.size(), b0 + BS);
            std::vector<double> wsum(NT, 0);
            auto work = [&](int t) {
                std::fill(gm[t].begin(), gm[t].end(), 0.0);
                std::fill(ge[t].begin(), ge[t].end(), 0.0);
                for (size_t k = b0 + t; k < b1; k += NT) {
                    const Sample& s = data[tr[k]];
                    double dm = 0, de = 0;
                    for (auto& e : s.f) { dm += wm[e.idx] * e.val; de += we[e.idx] * e.val; }
                    double v = s.v16 + s.w_mg * dm + s.w_eg * de;
                    double p = 1.0 / (1.0 + std::exp(-std::clamp(s.k_use * v, -20.0, 20.0)));
                    double g = s.wt * (p - s.target) * s.k_use;
                    for (auto& e : s.f) { gm[t][e.idx] += g * s.w_mg * e.val; ge[t][e.idx] += g * s.w_eg * e.val; }
                    wsum[t] += s.wt;
                }
            };
            std::vector<std::thread> th;
            for (int t = 0; t < NT; ++t) th.emplace_back(work, t);
            for (auto& x : th) x.join();
            double W = 0;
            for (double x : wsum) W += x;
            step++;
            double lr = lr0 * (0.05 + 0.95 * 0.5 * (1 + std::cos(M_PI * double(step) / double(total))));
            double bc1 = 1 - std::pow(0.9, step), bc2 = 1 - std::pow(0.999, step);
            for (int d = 0; d < D; ++d) {
                double a = 0, c = 0;
                for (int t = 0; t < NT; ++t) { a += gm[t][d]; c += ge[t][d]; }
                a = a / W + l2 * 1e-9 * wm[d];
                c = c / W + l2 * 1e-9 * we[d];
                mm[d] = 0.9 * mm[d] + 0.1 * a; vm[d] = 0.999 * vm[d] + 0.001 * a * a;
                me[d] = 0.9 * me[d] + 0.1 * c; ve[d] = 0.999 * ve[d] + 0.001 * c * c;
                wm[d] -= lr * (mm[d] / bc1) / (std::sqrt(vm[d] / bc2) + 1e-9);
                we[d] -= lr * (me[d] / bc1) / (std::sqrt(ve[d] / bc2) + 1e-9);
            }
            // material neutrality: occupancy-weighted mean of every piece plane (over all zones) is zero
            if (groups & 1) {
                for (int p = 0; p < PLANES; ++p) {
                    double sm = 0, se = 0, sc = 0;
                    for (int z = 0; z < nzt; ++z) for (int q = 0; q < 64; ++q) {
                        int d = z * ZSIZE + p * 64 + q;
                        sm += cnt[d] * wm[d]; se += cnt[d] * we[d]; sc += cnt[d];
                    }
                    if (sc <= 0) continue;
                    for (int z = 0; z < nzt; ++z) for (int q = 0; q < 64; ++q) {
                        int d = z * ZSIZE + p * 64 + q;
                        if (cnt[d] > 0) { wm[d] -= sm / sc; we[d] -= se / sc; }
                    }
                }
            }
        }
        if (ep == epochs - 1 || ep % 5 == 4) {
            double lt, bt, lv, bv;
            loss_eval(false, lt, bt);
            loss_eval(true, lv, bv);
            std::fprintf(stderr, "ep %d train KL %.6f (base %.6f, gain %.1f%%) val KL %.6f (base %.6f, gain %.1f%%)\n", ep, lt, bt,
                         100 * (1 - lt / bt), lv, bv, 100 * (1 - lv / bv));
        }
    }
    std::ofstream o(outp);
    o << "D " << D << " NZ " << NZ << " groups " << groups << " offpp " << OFF_PP << " offkb " << OFF_KB << "\n";
    for (int d = 0; d < D; ++d) o << d << " " << wm[d] << " " << we[d] << " " << cnt[d] << "\n";
    return 0;
}
