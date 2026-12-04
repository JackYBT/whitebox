// tools/fit_mech_v4.cpp — Strictly Material-Neutral Wave 4 Unified L-BFGS WDL Fitter.
// Combines:
//   - All 14 V2 blocks from data/v7v2 (0..32046)
//   - B15: Zero-Mean Empirical-Frequency-Centered SF19_MOBILITY_Q from data/v7v3_extra (slots 56..159 -> 32047..32150)
//   - B17: PHASE_NL6 (6 mutually-exclusive phases x 176 = 1,056 slots -> 32151..33206)
//   - B18: K4Z_OPPFLK (4 back-rank opposite-flank castling states x 608 = 2,432 slots -> 33207..35638)
// EVERY SINGLE positional block (BASE_PSQT, PHASE_NL, PHASE_NL6, K10Z, K12Z, K16Z, K6Z_OPPQ, K4Z_OPPFLK,
// and MobilityQ) is STRICTLY ZERO-MEAN CENTERED per piece type so Stockfish 16's material scale, SEE,
// and pruning thresholds stay 100% calibrated!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "mech_defs_v2.h"
using namespace Stockfish::MechV2;

static constexpr int B_E1_MOBQ   = 15; // 104 slots (empirically zero-mean per (q_off, pt)!)
static constexpr int B_PHASE_NL6 = 17; // 1056 slots (6 x 176)
static constexpr int B_K4Z_OPPF  = 18; // 2432 slots (4 x 608)
static constexpr int B4_NB       = 19;

static constexpr int MOB_OFF  = TOTAL_SLOTS;        // 32047
static constexpr int MOB_SZ   = 104;
static constexpr int PH6_OFF  = TOTAL_SLOTS + 104;  // 32151
static constexpr int PH6_SZ   = 1056;
static constexpr int OPF_OFF  = PH6_OFF + PH6_SZ;   // 33207
static constexpr int OPF_SZ   = 2432;
static constexpr int TOT_V4   = OPF_OFF + OPF_SZ;   // 35639

static inline double sigmoid(double x) {
    if (x >= 30.0) return 1.0 - 1e-13;
    if (x <= -30.0) return 1e-13;
    return 1.0 / (1.0 + std::exp(-x));
}
static inline double kl_bern(double y, double p) {
    p = std::clamp(p, 1e-12, 1.0 - 1e-12);
    double yc = std::clamp(y, 1e-12, 1.0 - 1e-12);
    return -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p))
           + (y * std::log(yc) + (1.0 - y) * std::log(1.0 - yc));
}

struct Dataset {
    size_t N = 0;
    std::vector<int64_t>  ip2, ip3, ip4;
    std::vector<uint16_t> ix2, ix3, ix4;
    std::vector<int8_t>   vl2, vl3, vl4;
    std::vector<double>   vb, a, b, k16, y;
    std::vector<uint32_t> tr_rows, va_rows;
    double mob_freq[MOB_SZ] = {};
};

static bool load_dataset(const std::string& p2, const std::string& p3, const std::string& p4,
                         const std::string& cdir, Dataset& ds) {
    std::vector<float> base;
    {
        std::ifstream f(p2 + "_base.f32", std::ios::binary | std::ios::ate);
        if (!f) return false;
        size_t bytes = size_t(f.tellg()); f.seekg(0);
        base.resize(bytes / sizeof(float));
        f.read(reinterpret_cast<char*>(base.data()), bytes);
    }
    ds.N = base.size() / 6;
    auto load_csr = [&](const std::string& pref, std::vector<int64_t>& ip, std::vector<uint16_t>& ix, std::vector<int8_t>& vl) {
        { std::ifstream f(pref + "_indptr.i64", std::ios::binary); ip.resize(ds.N + 1); f.read(reinterpret_cast<char*>(ip.data()), (ds.N + 1) * sizeof(int64_t)); }
        size_t nnz = size_t(ip[ds.N]);
        ix.resize(nnz); vl.resize(nnz);
        { std::ifstream f(pref + "_idx.u16", std::ios::binary); f.read(reinterpret_cast<char*>(ix.data()), nnz * sizeof(uint16_t)); }
        { std::ifstream f(pref + "_val.i8",  std::ios::binary); f.read(reinterpret_cast<char*>(vl.data()), nnz * sizeof(int8_t)); }
    };
    load_csr(p2, ds.ip2, ds.ix2, ds.vl2);
    load_csr(p3, ds.ip3, ds.ix3, ds.vl3);
    load_csr(p4, ds.ip4, ds.ix4, ds.vl4);

    std::vector<int32_t> lab(ds.N * 16);
    { std::ifstream f(cdir + "/corpus_v7_sf19.bin", std::ios::binary); f.read(reinterpret_cast<char*>(lab.data()), lab.size() * sizeof(int32_t)); }
    std::vector<uint8_t> is_val(ds.N, 0);
    {
        std::ifstream f(cdir + "/corpus_v7_meta.tsv"); std::string line; std::getline(f, line);
        size_t row = 0;
        while (row < ds.N && std::getline(f, line)) {
            size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
            if (t2 != std::string::npos && t2 + 1 < line.size()) is_val[row] = (line[t2 + 1] == '1') ? 1 : 0;
            ++row;
        }
    }
    ds.vb.resize(ds.N); ds.a.resize(ds.N); ds.b.resize(ds.N); ds.k16.resize(ds.N); ds.y.resize(ds.N);
    ds.tr_rows.reserve(ds.N); ds.va_rows.reserve(ds.N / 4);
    for (size_t i = 0; i < ds.N; ++i) {
        if (!(base[i*6+0] > 0.5f && lab[i*16+4] >= 0 && lab[i*16+8] == 1)) continue;
        double ph = base[i*6+2] / 128.0, sf = base[i*6+3] / 64.0, r50 = (200.0 - base[i*6+4]) / 214.0;
        double k16 = 0.0044 - 0.0026 * ph, k19 = 0.0033 - 0.0013 * ph;
        double v19 = double(base[i*6+5]) * 0.5 * (double(lab[i*16+3]) - double(lab[i*16+12]));
        ds.vb[i] = base[i*6+1]; ds.a[i] = ph * r50; ds.b[i] = (1.0 - ph) * sf * r50;
        ds.k16[i] = k16; ds.y[i] = sigmoid(k19 * v19);
        if (is_val[i]) ds.va_rows.push_back(uint32_t(i)); else ds.tr_rows.push_back(uint32_t(i));
    }
    // Empirical mobility frequency for exact material-neutral centering of E1_MOBQ!
    for (size_t k = 0; k < ds.tr_rows.size(); k += 4) {
        uint32_t i = ds.tr_rows[k];
        for (int64_t p = ds.ip3[i]; p < ds.ip3[i+1]; ++p) {
            int j = ds.ix3[p];
            if (j >= 56 && j < 160) ds.mob_freq[j - 56] += std::abs(double(ds.vl3[p]));
        }
    }
    return true;
}

static void zero_mean_vec(std::vector<int>& mg, std::vector<int>& eg, int off, int lo, int hi) {
    double sm = 0, se = 0; int cnt = hi - lo;
    for (int i = lo; i < hi; ++i) { sm += mg[off + i]; se += eg[off + i]; }
    int mm = int(std::llround(sm / cnt)), me = int(std::llround(se / cnt));
    for (int i = lo; i < hi; ++i) { mg[off + i] -= mm; eg[off + i] -= me; }
}

static void zero_mean_weighted(std::vector<int>& mg, std::vector<int>& eg, int off, int lo, int hi, const double* freq) {
    double sm = 0, se = 0, sw = 0;
    for (int i = lo; i < hi; ++i) { double w = std::max(1.0, freq[i]); sm += w * mg[off + i]; se += w * eg[off + i]; sw += w; }
    int mm = int(std::llround(sm / sw)), me = int(std::llround(se / sw));
    for (int i = lo; i < hi; ++i) { mg[off + i] -= mm; eg[off + i] -= me; }
}

static void zero_mean_kpsq(std::vector<int>& mg, std::vector<int>& eg, int off, int nzones) {
    const int ranges[5][2] = {{0, 48}, {48, 112}, {112, 176}, {176, 240}, {240, 304}};
    for (int is_opp = 0; is_opp < 2; ++is_opp) {
        int po = is_opp * 304;
        for (int pt = 0; pt < 5; ++pt) {
            double sm = 0, se = 0; int cnt = nzones * (ranges[pt][1] - ranges[pt][0]);
            for (int z = 0; z < nzones; ++z)
                for (int s = ranges[pt][0]; s < ranges[pt][1]; ++s) { sm += mg[off+z*608+po+s]; se += eg[off+z*608+po+s]; }
            int mm = int(std::llround(sm / cnt)), me = int(std::llround(se / cnt));
            for (int z = 0; z < nzones; ++z)
                for (int s = ranges[pt][0]; s < ranges[pt][1]; ++s) { mg[off+z*608+po+s] -= mm; eg[off+z*608+po+s] -= me; }
        }
    }
}

static double eval_kl(const Dataset& ds, const std::vector<uint32_t>& rows,
                      const std::vector<double>& wm, const std::vector<double>& we, int nthreads) {
    std::vector<double> sums(nthreads, 0.0);
    auto worker = [&](int tid) {
        size_t lo = (rows.size() * tid) / nthreads, hi = (rows.size() * (tid + 1)) / nthreads;
        double s = 0.0;
        for (size_t k = lo; k < hi; ++k) {
            uint32_t i = rows[k];
            double dm = 0.0, de = 0.0;
            for (int64_t p = ds.ip2[i]; p < ds.ip2[i+1]; ++p) { uint16_t j = ds.ix2[p]; double v = double(ds.vl2[p]); dm += v * wm[j]; de += v * we[j]; }
            for (int64_t p = ds.ip3[i]; p < ds.ip3[i+1]; ++p) {
                int raw = ds.ix3[p]; if (raw < 56) continue;
                int j = MOB_OFF + (raw - 56); double v = double(ds.vl3[p]); dm += v * wm[j]; de += v * we[j];
            }
            for (int64_t p = ds.ip4[i]; p < ds.ip4[i+1]; ++p) { int j = PH6_OFF + ds.ix4[p]; double v = double(ds.vl4[p]); dm += v * wm[j]; de += v * we[j]; }
            s += kl_bern(ds.y[i], sigmoid(ds.k16[i] * (ds.vb[i] + ds.a[i] * dm + ds.b[i] * de)));
        }
        sums[tid] = s;
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    double tot = 0.0; for (double s : sums) tot += s;
    return tot / double(rows.size());
}

struct FitConfig {
    std::string name, desc, out_json;
    bool use_blk[B4_NB] = {};
    double blk_l2[B4_NB] = {};
    bool full_train = false;
    double scale = 0.92;
    int max_iters = 170;
    int threads = 4;
};

static void run_fit(const Dataset& ds, const FitConfig& cfg) {
    std::vector<int> g2a(TOT_V4, -1), a2g;
    std::vector<double> a_l2;
    auto add_range = [&](int off, int sz, double l2v) {
        for (int s = 0; s < sz; ++s) { g2a[off + s] = int(a2g.size()); a2g.push_back(off + s); a_l2.push_back(l2v); }
    };
    for (int b = 0; b < B_NB; ++b) if (cfg.use_blk[b]) add_range(BLK_OFFSETS[b], BLK_SIZES[b], cfg.blk_l2[b]);
    if (cfg.use_blk[B_E1_MOBQ])   add_range(MOB_OFF, MOB_SZ, cfg.blk_l2[B_E1_MOBQ]);
    if (cfg.use_blk[B_PHASE_NL6]) add_range(PH6_OFF, PH6_SZ, cfg.blk_l2[B_PHASE_NL6]);
    if (cfg.use_blk[B_K4Z_OPPF])  add_range(OPF_OFF, OPF_SZ, cfg.blk_l2[B_K4Z_OPPF]);

    const int F = int(a2g.size()), D = 2 * F, nthreads = cfg.threads;
    const bool use_v3 = cfg.use_blk[B_E1_MOBQ];
    const bool use_v4 = cfg.use_blk[B_PHASE_NL6] || cfg.use_blk[B_K4Z_OPPF];

    // Build exact orthogonal zero-mean projection groups (active indices in 0..F-1) so L-BFGS
    // solves the EXACT constrained material-neutral WDL problem with ZERO post-hoc mean-chopping loss!
    struct ProjGrp { std::vector<int> aids; std::vector<double> wt; double w_norm2 = 0.0; };
    std::vector<ProjGrp> pgrps;
    auto add_unif_grp = [&](int off, int lo, int hi) {
        ProjGrp pg;
        for (int s = lo; s < hi; ++s) { int aid = g2a[off + s]; if (aid >= 0) { pg.aids.push_back(aid); pg.wt.push_back(1.0); } }
        if (pg.aids.size() > 1) { pg.w_norm2 = double(pg.aids.size()); pgrps.push_back(std::move(pg)); }
    };
    auto add_kpsq_grps = [&](int off, int nzones) {
        const int ranges[5][2] = {{0, 48}, {48, 112}, {112, 176}, {176, 240}, {240, 304}};
        for (int is_opp = 0; is_opp < 2; ++is_opp) {
            int po = is_opp * 304;
            for (int pt = 0; pt < 5; ++pt) {
                ProjGrp pg;
                for (int z = 0; z < nzones; ++z)
                    for (int s = ranges[pt][0]; s < ranges[pt][1]; ++s) {
                        int aid = g2a[off + z * 608 + po + s];
                        if (aid >= 0) { pg.aids.push_back(aid); pg.wt.push_back(1.0); }
                    }
                if (pg.aids.size() > 1) { pg.w_norm2 = double(pg.aids.size()); pgrps.push_back(std::move(pg)); }
            }
        }
    };
    if (cfg.use_blk[B_BASE_PSQT])
        for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
            add_unif_grp(BLK_OFFSETS[B_BASE_PSQT], lo, hi);
    if (cfg.use_blk[B_PHASE_NL])
        for (int r = 0; r < 3; ++r)
            for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
                add_unif_grp(BLK_OFFSETS[B_PHASE_NL] + r * 176, lo, hi);
    if (cfg.use_blk[B_PHASE_NL6])
        for (int r = 0; r < 6; ++r)
            for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
                add_unif_grp(PH6_OFF + r * 176, lo, hi);
    if (cfg.use_blk[B_K10Z])     add_kpsq_grps(BLK_OFFSETS[B_K10Z], 10);
    if (cfg.use_blk[B_K12Z])     add_kpsq_grps(BLK_OFFSETS[B_K12Z], 12);
    if (cfg.use_blk[B_K16Z])     add_kpsq_grps(BLK_OFFSETS[B_K16Z], 16);
    if (cfg.use_blk[B_K6Z_OPPQ]) add_kpsq_grps(BLK_OFFSETS[B_K6Z_OPPQ], 6);
    if (cfg.use_blk[B_K4Z_OPPF]) add_kpsq_grps(OPF_OFF, 4);
    if (cfg.use_blk[B_KPAWN_FULL]) {
        int off = BLK_OFFSETS[B_KPAWN_FULL];
        add_unif_grp(off, 0, 143); add_unif_grp(off, 143, 286);
        add_unif_grp(off, 286, 311); add_unif_grp(off, 311, 336);
    }
    if (cfg.use_blk[B_KREL_NP]) {
        int off = BLK_OFFSETS[B_KREL_NP];
        for (int p = 0; p < 8; ++p) {
            add_unif_grp(off, p * 165, (p + 1) * 165);
            add_unif_grp(off, 1320 + p * 25, 1320 + (p + 1) * 25);
        }
    }
    if (cfg.use_blk[B_E1_MOBQ]) {
        for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,9},{9,18},{18,32},{32,46},{46,61},{61,76},{76,104}}) {
            ProjGrp pg; double wn2 = 0.0;
            for (int s = lo; s < hi; ++s) {
                int aid = g2a[MOB_OFF + s];
                if (aid >= 0) { double w = std::max(1.0, ds.mob_freq[s]); pg.aids.push_back(aid); pg.wt.push_back(w); wn2 += w * w; }
            }
            if (pg.aids.size() > 1) { pg.w_norm2 = wn2; pgrps.push_back(std::move(pg)); }
        }
    }
    auto project_vec = [&](std::vector<double>& v) {
        for (const auto& pg : pgrps) {
            double dm = 0.0, de = 0.0;
            for (size_t k = 0; k < pg.aids.size(); ++k) {
                int a = pg.aids[k]; double w = pg.wt[k];
                dm += w * v[a]; de += w * v[F + a];
            }
            double cm = dm / pg.w_norm2, ce = de / pg.w_norm2;
            for (size_t k = 0; k < pg.aids.size(); ++k) {
                int a = pg.aids[k]; double w = pg.wt[k];
                v[a] -= cm * w; v[F + a] -= ce * w;
            }
        }
    };

    std::vector<uint32_t> fit_rows = ds.tr_rows;
    if (cfg.full_train) fit_rows.insert(fit_rows.end(), ds.va_rows.begin(), ds.va_rows.end());
    const size_t n_tr = fit_rows.size();

    constexpr double S = 100.0;
    std::vector<double> u(D, 0.0), g(D, 0.0);
    std::vector<std::vector<double>> g_buf(nthreads, std::vector<double>(D, 0.0));

    auto eval_fg = [&](const std::vector<double>& uv, std::vector<double>& grad) -> double {
        std::vector<double> loss_t(nthreads, 0.0);
        auto worker = [&](int tid) {
            size_t lo = (n_tr * tid) / nthreads, hi = (n_tr * (tid + 1)) / nthreads;
            auto& gb = g_buf[tid]; std::fill(gb.begin(), gb.end(), 0.0);
            double ls = 0.0;
            for (size_t k = lo; k < hi; ++k) {
                uint32_t i = fit_rows[k];
                double dm = 0.0, de = 0.0;
                int64_t p0 = ds.ip2[i], p1 = ds.ip2[i+1];
                for (int64_t p = p0; p < p1; ++p) { int aid = g2a[ds.ix2[p]]; if (aid < 0) continue; double v = double(ds.vl2[p]); dm += v * uv[aid]; de += v * uv[F + aid]; }
                if (use_v3) {
                    int64_t q0 = ds.ip3[i], q1 = ds.ip3[i+1];
                    for (int64_t p = q0; p < q1; ++p) {
                        int raw = ds.ix3[p]; if (raw < 56) continue;
                        int aid = g2a[MOB_OFF + raw - 56]; if (aid < 0) continue;
                        double v = double(ds.vl3[p]); dm += v * uv[aid]; de += v * uv[F + aid];
                    }
                }
                if (use_v4) {
                    int64_t r0 = ds.ip4[i], r1 = ds.ip4[i+1];
                    for (int64_t p = r0; p < r1; ++p) {
                        int aid = g2a[PH6_OFF + ds.ix4[p]]; if (aid < 0) continue;
                        double v = double(ds.vl4[p]); dm += v * uv[aid]; de += v * uv[F + aid];
                    }
                }
                double pred = ds.vb[i] + (ds.a[i] * dm + ds.b[i] * de) * S;
                double pr = sigmoid(ds.k16[i] * pred);
                ls += kl_bern(ds.y[i], pr);
                double gz = (pr - ds.y[i]) * ds.k16[i], gm = gz * ds.a[i], ge = gz * ds.b[i];
                for (int64_t p = p0; p < p1; ++p) { int aid = g2a[ds.ix2[p]]; if (aid < 0) continue; double v = double(ds.vl2[p]); gb[aid] += v * gm; gb[F + aid] += v * ge; }
                if (use_v3) {
                    int64_t q0 = ds.ip3[i], q1 = ds.ip3[i+1];
                    for (int64_t p = q0; p < q1; ++p) {
                        int raw = ds.ix3[p]; if (raw < 56) continue;
                        int aid = g2a[MOB_OFF + raw - 56]; if (aid < 0) continue;
                        double v = double(ds.vl3[p]); gb[aid] += v * gm; gb[F + aid] += v * ge;
                    }
                }
                if (use_v4) {
                    int64_t r0 = ds.ip4[i], r1 = ds.ip4[i+1];
                    for (int64_t p = r0; p < r1; ++p) {
                        int aid = g2a[PH6_OFF + ds.ix4[p]]; if (aid < 0) continue;
                        double v = double(ds.vl4[p]); gb[aid] += v * gm; gb[F + aid] += v * ge;
                    }
                }
            }
            loss_t[tid] = ls;
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
        double L = 0.0; for (double ls : loss_t) L += ls; L /= double(n_tr);
        std::fill(grad.begin(), grad.end(), 0.0);
        for (int t = 0; t < nthreads; ++t) { const auto& gb = g_buf[t]; for (int j = 0; j < D; ++j) grad[j] += gb[j]; }
        double invN = S / double(n_tr);
        for (int j = 0; j < F; ++j) {
            double wm = S * uv[j], we = S * uv[F + j], reg = a_l2[j];
            L += reg * (wm * wm + we * we);
            grad[j]     = grad[j]     * invN + 2.0 * reg * S * wm;
            grad[F + j] = grad[F + j] * invN + 2.0 * reg * S * we;
        }
        project_vec(grad);
        return L;
    };

    constexpr int M = 12;
    std::vector<std::vector<double>> s_hist, y_hist; std::vector<double> rho_hist;
    double f_cur = eval_fg(u, g);
    std::vector<double> u_new(D), g_new(D), dir(D), q(D);
    for (int it = 0; it < cfg.max_iters; ++it) {
        double gnorm = 0.0; for (int j = 0; j < D; ++j) gnorm += g[j] * g[j]; gnorm = std::sqrt(gnorm);
        if (gnorm < 1e-7) break;
        q = g; int kh = int(s_hist.size()); std::vector<double> alpha(kh, 0.0);
        for (int i = kh - 1; i >= 0; --i) {
            double dot = 0.0; for (int j = 0; j < D; ++j) dot += s_hist[i][j] * q[j];
            alpha[i] = rho_hist[i] * dot;
            for (int j = 0; j < D; ++j) q[j] -= alpha[i] * y_hist[i][j];
        }
        double gamma = 1.0;
        if (kh > 0) {
            double sy = 0.0, yy = 0.0;
            for (int j = 0; j < D; ++j) { sy += s_hist.back()[j]*y_hist.back()[j]; yy += y_hist.back()[j]*y_hist.back()[j]; }
            gamma = yy > 1e-20 ? sy / yy : 1.0;
        } else gamma = std::min(1.0, 1.0 / std::max(gnorm, 1.0));
        for (int j = 0; j < D; ++j) dir[j] = gamma * q[j];
        for (int i = 0; i < kh; ++i) {
            double dot = 0.0; for (int j = 0; j < D; ++j) dot += y_hist[i][j] * dir[j];
            double beta = rho_hist[i] * dot;
            for (int j = 0; j < D; ++j) dir[j] += s_hist[i][j] * (alpha[i] - beta);
        }
        double dg = 0.0; for (int j = 0; j < D; ++j) { dir[j] = -dir[j]; dg += dir[j] * g[j]; }
        if (dg >= 0.0) { s_hist.clear(); y_hist.clear(); rho_hist.clear(); for (int j = 0; j < D; ++j) dir[j] = -g[j]/std::max(gnorm,1.0); dg = -gnorm*gnorm/std::max(gnorm,1.0); }
        double step = 1.0, f_next = f_cur; bool ok_ls = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (int j = 0; j < D; ++j) u_new[j] = u[j] + step * dir[j];
            f_next = eval_fg(u_new, g_new);
            if (f_next <= f_cur + 1e-4 * step * dg) { ok_ls = true; break; }
            step *= 0.5;
        }
        if (!ok_ls) break;
        std::vector<double> sk(D), yk(D); double sy = 0.0;
        for (int j = 0; j < D; ++j) { sk[j] = u_new[j] - u[j]; yk[j] = g_new[j] - g[j]; sy += sk[j]*yk[j]; }
        double df = f_cur - f_next; u = u_new; g = g_new; f_cur = f_next;
        if (sy > 1e-16) {
            if (int(s_hist.size()) == M) { s_hist.erase(s_hist.begin()); y_hist.erase(y_hist.begin()); rho_hist.erase(rho_hist.begin()); }
            s_hist.push_back(std::move(sk)); y_hist.push_back(std::move(yk)); rho_hist.push_back(1.0 / sy);
        }
        if (it >= 10 && df < 1e-9) break;
    }

    std::vector<double> wm_raw(TOT_V4, 0.0), we_raw(TOT_V4, 0.0);
    for (int aid = 0; aid < F; ++aid) { wm_raw[a2g[aid]] = S * u[aid]; we_raw[a2g[aid]] = S * u[F + aid]; }
    std::vector<int> mg_i(TOT_V4, 0), eg_i(TOT_V4, 0);
    for (int j = 0; j < TOT_V4; ++j) { mg_i[j] = int(std::llround(wm_raw[j] * cfg.scale)); eg_i[j] = int(std::llround(we_raw[j] * cfg.scale)); }

    // STRICT MATERIAL-NEUTRAL ZERO-MEAN CENTERING ON EVERY SINGLE POSITIONAL TABLE!
    if (cfg.use_blk[B_BASE_PSQT]) {
        int off = BLK_OFFSETS[B_BASE_PSQT];
        for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
            zero_mean_vec(mg_i, eg_i, off, lo, hi);
    }
    if (cfg.use_blk[B_PHASE_NL]) {
        int off = BLK_OFFSETS[B_PHASE_NL];
        for (int r = 0; r < 3; ++r)
            for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
                zero_mean_vec(mg_i, eg_i, off + r * 176, lo, hi);
    }
    if (cfg.use_blk[B_PHASE_NL6]) {
        for (int r = 0; r < 6; ++r)
            for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,48},{48,80},{80,112},{112,144},{144,176}})
                zero_mean_vec(mg_i, eg_i, PH6_OFF + r * 176, lo, hi);
    }
    if (cfg.use_blk[B_K10Z])     zero_mean_kpsq(mg_i, eg_i, BLK_OFFSETS[B_K10Z], 10);
    if (cfg.use_blk[B_K12Z])     zero_mean_kpsq(mg_i, eg_i, BLK_OFFSETS[B_K12Z], 12);
    if (cfg.use_blk[B_K16Z])     zero_mean_kpsq(mg_i, eg_i, BLK_OFFSETS[B_K16Z], 16);
    if (cfg.use_blk[B_K6Z_OPPQ]) zero_mean_kpsq(mg_i, eg_i, BLK_OFFSETS[B_K6Z_OPPQ], 6);
    if (cfg.use_blk[B_K4Z_OPPF]) zero_mean_kpsq(mg_i, eg_i, OPF_OFF, 4);
    if (cfg.use_blk[B_KPAWN_FULL]) {
        int off = BLK_OFFSETS[B_KPAWN_FULL];
        zero_mean_vec(mg_i, eg_i, off, 0, 143); zero_mean_vec(mg_i, eg_i, off, 143, 286);
        zero_mean_vec(mg_i, eg_i, off, 286, 311); zero_mean_vec(mg_i, eg_i, off, 311, 336);
    }
    if (cfg.use_blk[B_KREL_NP]) {
        int off = BLK_OFFSETS[B_KREL_NP];
        for (int p = 0; p < 8; ++p) {
            zero_mean_vec(mg_i, eg_i, off, p * 165, (p + 1) * 165);
            zero_mean_vec(mg_i, eg_i, off, 1320 + p * 25, 1320 + (p + 1) * 25);
        }
    }
    if (cfg.use_blk[B_E1_MOBQ]) {
        // Empirical-frequency zero-mean per (q_off, piece_type): GUARANTEES E[delta_mob | pt, q_off] = 0!
        for (auto [lo, hi] : std::vector<std::pair<int,int>>{{0,9},{9,18},{18,32},{32,46},{46,61},{61,76},{76,104}})
            zero_mean_weighted(mg_i, eg_i, MOB_OFF, lo, hi, ds.mob_freq);
    }

    std::vector<double> wm_fin(TOT_V4, 0.0), we_fin(TOT_V4, 0.0), zeros(TOT_V4, 0.0);
    int max_w = 0, nnz_ints = 0;
    for (int aid = 0; aid < F; ++aid) {
        int j = a2g[aid]; wm_fin[j] = mg_i[j]; we_fin[j] = eg_i[j];
        max_w = std::max(max_w, std::max(std::abs(mg_i[j]), std::abs(eg_i[j])));
        if (mg_i[j]) nnz_ints++; if (eg_i[j]) nnz_ints++;
    }
    double kl0 = eval_kl(ds, ds.va_rows, zeros, zeros, nthreads);
    double kl1 = eval_kl(ds, ds.va_rows, wm_raw, we_raw, nthreads);
    double klf = eval_kl(ds, ds.va_rows, wm_fin, we_fin, nthreads);
    std::printf("%-26s | slots=%5d (ints=%5d, nnz=%5d) | KL0=%.5f -> raw=%.5f (%+.2fe-4, %5.2f%%) -> fin=%.5f (%+.2fe-4, %5.2f%%) | max=%d\n",
                cfg.name.c_str(), F, 2*F, nnz_ints, kl0, kl1, (kl1-kl0)*1e4, (kl0-kl1)/kl0*100.0, klf, (klf-kl0)*1e4, (kl0-klf)/kl0*100.0, max_w);
    std::fflush(stdout);

    if (!cfg.out_json.empty()) {
        std::ofstream ofs(cfg.out_json);
        ofs << "{\n  \"name\": \"" << cfg.name << "\",\n  \"desc\": \"" << cfg.desc << "\",\n";
        ofs << "  \"n_slots\": " << F << ",\n  \"n_vals\": " << (2*F) << ",\n  \"nnz_vals\": " << nnz_ints << ",\n";
        ofs << "  \"scale\": " << cfg.scale << ",\n";
        ofs << "  \"kl0\": " << std::fixed << std::setprecision(7) << kl0 << ",\n";
        ofs << "  \"kl_raw\": " << kl1 << ",\n  \"kl_fin\": " << klf << ",\n";
        ofs << "  \"kl_red_raw_pct\": " << std::setprecision(3) << ((kl0-kl1)/kl0*100.0) << ",\n";
        ofs << "  \"kl_red_fin_pct\": " << ((kl0-klf)/kl0*100.0) << ",\n  \"blocks\": {\n";
        bool first_b = true;
        auto write_blk = [&](int b, int off, int sz) {
            if (!first_b) ofs << ",\n";
            first_b = false;
            ofs << "    \"" << b << "\": {\"mg\": [";
            for (int s = 0; s < sz; ++s) { if (s) ofs << ","; ofs << mg_i[off+s]; }
            ofs << "], \"eg\": [";
            for (int s = 0; s < sz; ++s) { if (s) ofs << ","; ofs << eg_i[off+s]; }
            ofs << "]}";
        };
        for (int b = 0; b < B_NB; ++b) if (cfg.use_blk[b]) write_blk(b, BLK_OFFSETS[b], BLK_SIZES[b]);
        if (cfg.use_blk[B_E1_MOBQ])   write_blk(B_E1_MOBQ,   MOB_OFF, MOB_SZ);
        if (cfg.use_blk[B_PHASE_NL6]) write_blk(B_PHASE_NL6, PH6_OFF, PH6_SZ);
        if (cfg.use_blk[B_K4Z_OPPF])  write_blk(B_K4Z_OPPF,  OPF_OFF, OPF_SZ);
        ofs << "\n  }\n}\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 6) { std::cerr << "Usage: fit_mech_v4 <p2> <p3> <p4> <corpus_dir> <specs.tsv>\n"; return 1; }
    Dataset ds;
    if (!load_dataset(argv[1], argv[2], argv[3], argv[4], ds)) return 1;
    std::cerr << "Loaded V4 dataset: N=" << ds.N << ", tr=" << ds.tr_rows.size() << ", va=" << ds.va_rows.size() << "\n";
    std::ifstream ifs(argv[5]); std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols; std::stringstream ss(line); std::string it;
        while (std::getline(ss, it, '\t')) cols.push_back(it);
        if (cols.size() < 8) continue;
        FitConfig cfg;
        cfg.name = cols[0];
        double l2_b = std::stod(cols[2]), l2_k = std::stod(cols[3]), l2_s = std::stod(cols[4]);
        cfg.scale = std::stod(cols[5]);
        cfg.out_json = cols[6];
        cfg.desc = cols[7];
        if (cols.size() >= 9 && cols[8] == "1") cfg.full_train = true;
        std::stringstream bs(cols[1]);
        while (std::getline(bs, it, ',')) {
            int b = std::stoi(it);
            if (b >= 0 && b < B4_NB) {
                cfg.use_blk[b] = true;
                if (b == B_K10Z || b == B_K12Z || b == B_K16Z || b == B_K6Z_OPPQ || b == B_K4Z_OPPF || b == B_KREL_NP || b == B_KBOX7_DIST || b == B_PHASE_NL || b == B_PHASE_NL6) cfg.blk_l2[b] = l2_k;
                else if (b == B_FAST_RAYS || b == B_E1_MOBQ) cfg.blk_l2[b] = l2_s;
                else cfg.blk_l2[b] = l2_b;
            }
        }
        run_fit(ds, cfg);
    }
    return 0;
}
