// mech_inspector.cpp — White-box Stockfish 19 (SFNNv16, commit edb0d9db, nn-1a298aa575a0.nnue)
// mechanistic analysis tool: weight dump, exact branch ablations, exact analytical backprop
// (input x gradient attribution & per-bucket accumulator Jacobians), single-channel causal ablations,
// and quiet-child sibling generation.
//
// WEIGHT RULE DISCLOSURE: This tool reads SF19 weights and activations solely for scientific discovery
// and mechanistic explanation. No numbers from SF19 weights are ever exported into engine code.

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "attacks.h"
#include "bitboard.h"
#include "evaluate.h"
#include "misc.h"
#include "movegen.h"
#include "position.h"
#include "types.h"

#define private public
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "nnue/nnue_architecture.h"
#include "nnue/nnue_common.h"
#include "nnue/nnue_feature_transformer.h"
#include "nnue/features/full_threats.h"
#include "nnue/features/half_ka_v2_hm.h"
#include "nnue/features/pp_3wide.h"
#undef private
#include "nnue/features/full_threats.cpp"
#include "nnue/features/pp_3wide.cpp"

using namespace Stockfish;
using namespace Stockfish::Eval::NNUE;

static std::unique_ptr<Network> load_net(const std::string& net_path) {
    auto net = std::make_unique<Network>();
    std::ifstream ifs(net_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "ERROR: cannot open net: " << net_path << "\n";
        std::exit(1);
    }
    auto desc = net->load(ifs);
    if (!desc.has_value()) {
        std::cerr << "ERROR: failed to load net: " << net_path << "\n";
        std::exit(1);
    }
    std::cerr << "Loaded SF19 net: " << net_path << " (" << *desc << ")\n";
    return net;
}

static std::vector<std::string> read_fens(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "ERROR: cannot open FEN file: " << path << "\n";
        std::exit(1);
    }
    std::vector<std::string> fens;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab != std::string::npos) {
            std::string c0 = line.substr(0, tab);
            if (c0.find('/') != std::string::npos) line = c0;
            else {
                auto tab2 = line.find('\t', tab + 1);
                line = line.substr(tab + 1, tab2 == std::string::npos ? std::string::npos : tab2 - tab - 1);
            }
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty()) fens.push_back(line);
    }
    return fens;
}

static std::string flip_turn_fen(const std::string& fen) {
    std::istringstream iss(fen);
    std::string board, stm, castling, ep, hm, fm;
    iss >> board >> stm >> castling >> ep >> hm >> fm;
    std::string nstm = (stm == "w") ? "b" : "w";
    if (hm.empty()) hm = "0";
    if (fm.empty()) fm = "1";
    return board + " " + nstm + " " + castling + " - " + hm + " " + fm;
}

static int32_t sf19_final_from_parts(const Position& pos, int32_t psqt, int32_t positional) {
    int32_t nnue = psqt + positional;
    int32_t nnueComplexity = std::abs(psqt - positional);
    nnue -= int32_t((int64_t(nnue) * nnueComplexity) / 18236);
    int32_t material = 534 * pos.count<PAWN>() + pos.non_pawn_material();
    int32_t v = nnue + int32_t((int64_t(nnue) * material) / 91000);
    v -= v * pos.rule50_count() / 199;
    v = std::clamp<int32_t>(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
    return v;
}

// Unscrambled float copies of the 8 MLP layer stacks for exact analytical backprop.
struct UnscrambledMLP {
    std::array<std::vector<float>, LayerStacks> fc0_w; // [32 * 1024]
    std::array<std::vector<float>, LayerStacks> fc0_b; // [32]
    std::array<std::vector<float>, LayerStacks> fc1_w; // [32 * 64]
    std::array<std::vector<float>, LayerStacks> fc1_b; // [32]
    std::array<std::vector<float>, LayerStacks> fc2_w; // [128]
    std::array<float, LayerStacks>              fc2_b;
    std::unique_ptr<FeatureTransformer>         ft_unperm; // unpermuted FT!

    void init(const Network& net) {
        ft_unperm = std::make_unique<FeatureTransformer>(net.featureTransformer);
        ft_unperm->unpermute_weights();
        for (IndexType b = 0; b < LayerStacks; ++b) {
            const auto& arch = net.network[b];
            fc0_w[b].resize(L2 * L1);
            fc0_b[b].resize(L2);
            for (IndexType i = 0; i < L2; ++i) fc0_b[b][i] = float(arch.fc_0.biases[i]);
            for (IndexType i = 0; i < L2 * L1; ++i)
                fc0_w[b][i] = float(arch.fc_0.weights[decltype(arch.fc_0)::get_weight_index(i)]);

            fc1_w[b].resize(L3 * (L2 * 2));
            fc1_b[b].resize(L3);
            for (IndexType i = 0; i < L3; ++i) fc1_b[b][i] = float(arch.fc_1.biases[i]);
            for (IndexType i = 0; i < L3 * (L2 * 2); ++i)
                fc1_w[b][i] = float(arch.fc_1.weights[decltype(arch.fc_1)::get_weight_index(i)]);

            fc2_w[b].resize(L2 * 2 + L3 * 2);
            fc2_b[b] = float(arch.fc_2.biases[0]);
            for (IndexType i = 0; i < (L2 * 2 + L3 * 2); ++i)
                fc2_w[b][i] = float(arch.fc_2.weights[decltype(arch.fc_2)::get_weight_index(i)]);
        }
    }

    // Exact unpermuted transform: acc[WHITE/BLACK][0..1023] -> tf[0..1023] (512 STM + 512 NSTM)
    static void acc_to_tf(
        const std::array<std::array<i16, L1>, 2>& acc,
        Color stm,
        std::array<uint8_t, L1>& tf_out,
        std::array<float, L1>& tf_float_out)
    {
        const Color persp[2] = {stm, ~stm};
        for (int p = 0; p < 2; ++p) {
            const auto& a = acc[persp[p]];
            int off = p * 512;
            for (int j = 0; j < 512; ++j) {
                int s0 = std::clamp<int>(a[j], 0, FtMaxVal);
                int s1 = std::clamp<int>(a[j + 512], 0, FtMaxVal);
                uint8_t q = uint8_t((unsigned(s0 * s1)) / 512);
                tf_out[off + j] = q;
                tf_float_out[off + j] = float(q);
            }
        }
    }

    // Forward + exact analytical backprop through MLP (returns pos_cp in float, STM POV).
    // Also outputs dpos_dtf[1024] (cp per unit tf), dpos_dacc[2][1024] (cp per unit acc, [0]=STM, [1]=NSTM),
    // and fc0_out[32], dpos_dfc0[32].
    float forward_backward(
        int bucket,
        const std::array<std::array<i16, L1>, 2>& acc,
        Color stm,
        std::array<uint8_t, L1>& tf_u8,
        std::array<float, L1>& dpos_dtf,
        std::array<std::array<float, L1>, 2>& dpos_dacc,
        std::array<float, L2>& fc0_val,
        std::array<float, L2>& dpos_dfc0) const
    {
        constexpr float OUT_SCALE_CP = 600.0f / (float(HiddenOneVal) * float(1U << WeightScaleBits) * 2.0f);
        // Note: fwdOut * (600 * OutputScale) / (128 * 64 * 2) / OutputScale = fwdOut * 600 / 16384.
        std::array<float, L1> tf{};
        acc_to_tf(acc, stm, tf_u8, tf);

        // fc_0
        const float* w0 = fc0_w[bucket].data();
        const float* b0 = fc0_b[bucket].data();
        float z0[L2];
        for (int k = 0; k < L2; ++k) {
            float s = b0[k];
            const float* row = w0 + k * L1;
            for (int i = 0; i < L1; ++i) s += row[i] * tf[i];
            z0[k] = s;
            fc0_val[k] = s;
        }

        // ac_sqr_0 (shift 2*7+7 = 21) and ac_0 (shift 7) — exact integer forward + smooth analytical derivative!
        constexpr float INV_SQR0 = 1.0f / float(1LL << 21);
        constexpr float INV_LIN0 = 1.0f / float(1LL << 7);
        float c0[L2 * 2];
        float dsqr0[L2], dlin0[L2];
        for (int k = 0; k < L2; ++k) {
            int32_t xi = int32_t(std::lround(z0[k]));
            float x = float(xi);
            int64_t sqi = (int64_t(xi) * int64_t(xi)) >> 21;
            if (sqi >= 127) { c0[k] = 127.0f; dsqr0[k] = 0.0f; }
            else            { c0[k] = float(sqi); dsqr0[k] = 2.0f * x * INV_SQR0; }

            int32_t lni = xi >> 7;
            if (lni <= 0)        { c0[L2 + k] = 0.0f;   dlin0[k] = (xi > 0 ? INV_LIN0 : 0.0f); }
            else if (lni >= 127) { c0[L2 + k] = 127.0f; dlin0[k] = 0.0f; }
            else                 { c0[L2 + k] = float(lni); dlin0[k] = INV_LIN0; }
        }

        // fc_1
        const float* w1 = fc1_w[bucket].data();
        const float* b1 = fc1_b[bucket].data();
        float z1[L3];
        for (int k = 0; k < L3; ++k) {
            float s = b1[k];
            const float* row = w1 + k * (L2 * 2);
            for (int i = 0; i < L2 * 2; ++i) s += row[i] * c0[i];
            z1[k] = s;
        }

        // ac_sqr_1 (shift 2*6+7 = 19) and ac_1 (shift 6)
        constexpr float INV_SQR1 = 1.0f / float(1LL << 19);
        constexpr float INV_LIN1 = 1.0f / float(1LL << 6);
        float c1[L3 * 2];
        float dsqr1[L3], dlin1[L3];
        for (int k = 0; k < L3; ++k) {
            int32_t xi = int32_t(std::lround(z1[k]));
            float x = float(xi);
            int64_t sqi = (int64_t(xi) * int64_t(xi)) >> 19;
            if (sqi >= 127) { c1[k] = 127.0f; dsqr1[k] = 0.0f; }
            else            { c1[k] = float(sqi); dsqr1[k] = 2.0f * x * INV_SQR1; }

            int32_t lni = xi >> 6;
            if (lni <= 0)        { c1[L3 + k] = 0.0f;   dlin1[k] = (xi > 0 ? INV_LIN1 : 0.0f); }
            else if (lni >= 127) { c1[L3 + k] = 127.0f; dlin1[k] = 0.0f; }
            else                 { c1[L3 + k] = float(lni); dlin1[k] = INV_LIN1; }
        }

        // fc_2: concat [c0[0..63], c1[0..63]]
        const float* w2 = fc2_w[bucket].data();
        float z2 = fc2_b[bucket];
        for (int i = 0; i < L2 * 2; ++i) z2 += w2[i] * c0[i];
        for (int i = 0; i < L3 * 2; ++i) z2 += w2[L2 * 2 + i] * c1[i];

        float skip0 = z0[L2 - 2] - z0[L2 - 1];
        float fwdOut = z2 + skip0;
        float pos_cp = fwdOut * OUT_SCALE_CP;

        // Backward pass (all derivatives in centipawns!)
        float dc0[L2 * 2];
        float dz1[L3];
        for (int k = 0; k < L3; ++k) {
            float g_sqr = OUT_SCALE_CP * w2[L2 * 2 + k];
            float g_lin = OUT_SCALE_CP * w2[L2 * 2 + L3 + k];
            dz1[k] = g_sqr * dsqr1[k] + g_lin * dlin1[k];
        }
        for (int i = 0; i < L2 * 2; ++i) {
            float g = OUT_SCALE_CP * w2[i];
            for (int k = 0; k < L3; ++k) g += dz1[k] * w1[k * (L2 * 2) + i];
            dc0[i] = g;
        }
        float dz0[L2];
        for (int k = 0; k < L2; ++k) {
            float g = dc0[k] * dsqr0[k] + dc0[L2 + k] * dlin0[k];
            if (k == L2 - 2) g += OUT_SCALE_CP;
            if (k == L2 - 1) g -= OUT_SCALE_CP;
            dz0[k] = g;
            dpos_dfc0[k] = g;
        }
        // dpos_dtf[1024] = fc0_w^T * dz0
        dpos_dtf.fill(0.0f);
        for (int k = 0; k < L2; ++k) {
            float g = dz0[k];
            if (g == 0.0f) continue;
            const float* row = w0 + k * L1;
            for (int i = 0; i < L1; ++i) dpos_dtf[i] += g * row[i];
        }

        // Backprop through pairwise product tf[p*512 + j] = clamp(a0)*clamp(a1)/512
        const Color persp[2] = {stm, ~stm};
        for (int p = 0; p < 2; ++p) {
            const auto& a = acc[persp[p]];
            auto& da = dpos_dacc[p];
            int off = p * 512;
            for (int j = 0; j < 512; ++j) {
                float g_tf = dpos_dtf[off + j];
                int raw0 = a[j], raw1 = a[j + 512];
                int c_a0 = std::clamp(raw0, 0, FtMaxVal);
                int c_a1 = std::clamp(raw1, 0, FtMaxVal);
                float d0 = (raw0 > 0 && raw0 < FtMaxVal) ? (g_tf * float(c_a1) / 512.0f) : 0.0f;
                float d1 = (raw1 > 0 && raw1 < FtMaxVal) ? (g_tf * float(c_a0) / 512.0f) : 0.0f;
                da[j]       = d0;
                da[j + 512] = d1;
            }
        }
        return pos_cp;
    }

    // Fast integer-exact forward from arbitrary tf_u8 (for exact single-channel causal ablation!)
    float forward_from_tf(int bucket, const std::array<uint8_t, L1>& tf_u8) const {
        constexpr float OUT_SCALE_CP = 600.0f / (float(HiddenOneVal) * float(1U << WeightScaleBits) * 2.0f);
        const float* w0 = fc0_w[bucket].data();
        const float* b0 = fc0_b[bucket].data();
        float z0[L2];
        for (int k = 0; k < L2; ++k) {
            float s = b0[k];
            const float* row = w0 + k * L1;
            for (int i = 0; i < L1; ++i) s += row[i] * float(tf_u8[i]);
            z0[k] = s;
        }
        float c0[L2 * 2];
        for (int k = 0; k < L2; ++k) {
            int32_t xi = int32_t(std::lround(z0[k]));
            c0[k] = float(std::min<int64_t>(127, (int64_t(xi) * int64_t(xi)) >> 21));
            c0[L2 + k] = float(std::clamp<int32_t>(xi >> 7, 0, 127));
        }
        const float* w1 = fc1_w[bucket].data();
        const float* b1 = fc1_b[bucket].data();
        float z1[L3];
        for (int k = 0; k < L3; ++k) {
            float s = b1[k];
            const float* row = w1 + k * (L2 * 2);
            for (int i = 0; i < L2 * 2; ++i) s += row[i] * c0[i];
            z1[k] = s;
        }
        float c1[L3 * 2];
        for (int k = 0; k < L3; ++k) {
            int32_t xi = int32_t(std::lround(z1[k]));
            c1[k] = float(std::min<int64_t>(127, (int64_t(xi) * int64_t(xi)) >> 19));
            c1[L3 + k] = float(std::clamp<int32_t>(xi >> 6, 0, 127));
        }
        const float* w2 = fc2_w[bucket].data();
        float z2 = fc2_b[bucket];
        for (int i = 0; i < L2 * 2; ++i) z2 += w2[i] * c0[i];
        for (int i = 0; i < L3 * 2; ++i) z2 += w2[L2 * 2 + i] * c1[i];
        return (z2 + z0[L2 - 2] - z0[L2 - 1]) * OUT_SCALE_CP;
    }
};

static void compute_accumulators_unperm(
    const FeatureTransformer& ft, // UNPERMUTED!
    const Position& pos,
    int bucket,
    std::array<std::array<i16, L1>, 2>& acc_full,
    std::array<std::array<i16, L1>, 2>& acc_no_threats,
    std::array<std::array<i16, L1>, 2>& acc_no_pp3wide,
    std::array<std::array<i16, L1>, 2>& acc_only_halfka,
    std::array<std::array<i16, L1>, 2>& acc_only_threats,
    int32_t& psqt_halfka_out,
    int32_t& psqt_threats_out,
    int32_t& psqt_pp3wide_out)
{
    int32_t phk[2] = {0, 0}, pth[2] = {0, 0}, ppp[2] = {0, 0};
    for (Color p : {WHITE, BLACK}) {
        std::array<i16, L1> a_hk = ft.biases;
        const Square ksq = pos.square<KING>(p);
        Bitboard bb = pos.pieces();
        while (bb) {
            Square sq = pop_lsb(bb);
            Piece pc = pos.piece_on(sq);
            IndexType idx = Features::HalfKAv2_hm::make_index(p, sq, pc, ksq);
            const i16* w = &ft.weights[idx * L1];
            for (IndexType j = 0; j < L1; ++j) a_hk[j] += w[j];
            phk[p] += ft.psqtWeights[idx * PSQTBuckets + bucket];
        }

        std::array<i16, L1> a_th{};
        Features::FullThreats::IndexList th_list;
        Features::FullThreats::append_active_indices(p, pos, th_list);
        for (int i = 0; i < th_list.ssize(); ++i) {
            IndexType idx = th_list[i];
            const i8* w = &ft.threatAndPpWeights[idx * L1];
            for (IndexType j = 0; j < L1; ++j) a_th[j] += w[j];
            pth[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bucket];
        }

        std::array<i16, L1> a_pp{};
        Features::PP_3Wide::IndexList pp_list;
        Features::PP_3Wide::append_active_indices(p, pos, pp_list);
        for (int i = 0; i < pp_list.ssize(); ++i) {
            IndexType idx = pp_list[i];
            const i8* w = &ft.threatAndPpWeights[idx * L1];
            for (IndexType j = 0; j < L1; ++j) a_pp[j] += w[j];
            ppp[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bucket];
        }

        for (IndexType j = 0; j < L1; ++j) {
            acc_only_halfka[p][j]  = a_hk[j];
            acc_only_threats[p][j] = i16(ft.biases[j] + a_th[j]);
            acc_no_threats[p][j]   = i16(a_hk[j] + a_pp[j]);
            acc_no_pp3wide[p][j]   = i16(a_hk[j] + a_th[j]);
            acc_full[p][j]         = i16(a_hk[j] + a_th[j] + a_pp[j]);
        }
    }
    Color stm = pos.side_to_move();
    Color nstm = ~stm;
    psqt_halfka_out  = ((phk[stm] - phk[nstm]) / 2) / OutputScale;
    psqt_threats_out = ((pth[stm] - pth[nstm]) / 2) / OutputScale;
    psqt_pp3wide_out = ((ppp[stm] - ppp[nstm]) / 2) / OutputScale;
}

static int cmd_dump(const std::string& net_path, const std::string& out_dir) {
    auto net = load_net(net_path);
    std::filesystem::create_directories(out_dir);
    UnscrambledMLP mlp;
    mlp.init(*net);

    auto write_bin = [&](const std::string& name, const void* data, size_t bytes) {
        std::ofstream ofs(out_dir + "/" + name, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data), bytes);
        if (!ofs) { std::cerr << "Write failed: " << name << "\n"; std::exit(1); }
    };

    const auto& ft = *mlp.ft_unperm;
    write_bin("ft_biases.i16", ft.biases.data(), ft.biases.size() * sizeof(BiasType));
    write_bin("psqt_halfka.i32", ft.psqtWeights.data(), ft.psqtWeights.size() * sizeof(PSQTWeightType));
    write_bin("psqt_threats.i32", ft.threatAndPpPsqtWeights.data(), FeatureTransformer::ThreatPsqtWeightSize * sizeof(PSQTWeightType));
    write_bin("psqt_pp3wide.i32", ft.threatAndPpPsqtWeights.data() + FeatureTransformer::ThreatPsqtWeightSize, FeatureTransformer::PairPsqtWeightSize * sizeof(PSQTWeightType));
    write_bin("ft_weights.i16", ft.weights.data(), ft.weights.size() * sizeof(WeightType));
    write_bin("ft_threat_weights.i8", ft.threatAndPpWeights.data(), FeatureTransformer::ThreatWeightSize * sizeof(ThreatWeightType));
    write_bin("ft_pp3wide_weights.i8", ft.threatAndPpWeights.data() + FeatureTransformer::ThreatWeightSize, FeatureTransformer::PairWeightSize * sizeof(ThreatWeightType));

    // Unscrambled FC weights as float32 for direct numpy analysis
    std::vector<float> fc0w, fc0b, fc1w, fc1b, fc2w, fc2b;
    for (IndexType b = 0; b < LayerStacks; ++b) {
        fc0w.insert(fc0w.end(), mlp.fc0_w[b].begin(), mlp.fc0_w[b].end());
        fc0b.insert(fc0b.end(), mlp.fc0_b[b].begin(), mlp.fc0_b[b].end());
        fc1w.insert(fc1w.end(), mlp.fc1_w[b].begin(), mlp.fc1_w[b].end());
        fc1b.insert(fc1b.end(), mlp.fc1_b[b].begin(), mlp.fc1_b[b].end());
        fc2w.insert(fc2w.end(), mlp.fc2_w[b].begin(), mlp.fc2_w[b].end());
        fc2b.push_back(mlp.fc2_b[b]);
    }
    write_bin("fc0_w.f32", fc0w.data(), fc0w.size() * sizeof(float));
    write_bin("fc0_b.f32", fc0b.data(), fc0b.size() * sizeof(float));
    write_bin("fc1_w.f32", fc1w.data(), fc1w.size() * sizeof(float));
    write_bin("fc1_b.f32", fc1b.data(), fc1b.size() * sizeof(float));
    write_bin("fc2_w.f32", fc2w.data(), fc2w.size() * sizeof(float));
    write_bin("fc2_b.f32", fc2b.data(), fc2b.size() * sizeof(float));

    // Exact FullThreats decode table (orientation=0: WHITE persp, ksq=SQ_A1)
    struct ThreatEntry { int32_t idx; int8_t attacker, attacked, from_sq, to_sq; };
    std::vector<ThreatEntry> th_entries;
    const Piece all_pcs[12] = {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
                               B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING};
    for (Piece attkr : all_pcs) {
        PieceType pt = type_of(attkr);
        if (pt == KING) continue;
        for (Square from = SQ_A1; from <= SQ_H8; ++from) {
            if (pt == PAWN && (from < SQ_A2 || from > SQ_H7)) continue;
            Bitboard att = (pt == PAWN) ? Attacks::PseudoAttacks[color_of(attkr)][from]
                                        : Attacks::PseudoAttacks[pt][from];
            while (att) {
                Square to = pop_lsb(att);
                for (Piece attkd : all_pcs) {
                    IndexType idx = Features::FullThreats::make_index(WHITE, attkr, from, to, attkd, SQ_A1);
                    if (idx < Features::FullThreats::Dimensions)
                        th_entries.push_back({int32_t(idx), int8_t(attkr), int8_t(attkd), int8_t(from), int8_t(to)});
                }
            }
        }
    }
    write_bin("threat_decode.bin", th_entries.data(), th_entries.size() * sizeof(ThreatEntry));

    // Exact PP_3Wide decode table (orientation=0: WHITE persp, ksq=SQ_A1)
    struct PpEntry { int32_t idx; int8_t c1, s1, c2, s2; };
    std::vector<PpEntry> pp_entries;
    for (int idA = 0; idA < 96; ++idA) {
        Color cA = Color(idA / 48);
        Square sA = Square(SQ_A2 + (idA % 48));
        for (int idB = idA + 1; idB < 96; ++idB) {
            Color cB = Color(idB / 48);
            Square sB = Square(SQ_A2 + (idB % 48));
            if (!(pawn_pair_bb(sA) & sB)) continue;
            IndexType idx = Features::PP_3Wide::make_index(WHITE, cA, sA, sB, cB, SQ_A1) - Features::PP_3Wide::IndexBase;
            pp_entries.push_back({int32_t(idx), int8_t(cA), int8_t(sA), int8_t(cB), int8_t(sB)});
        }
    }
    write_bin("pp3wide_decode.bin", pp_entries.data(), pp_entries.size() * sizeof(PpEntry));
    std::cerr << "Dumped weights to " << out_dir
              << " (threats decoded=" << th_entries.size()
              << ", pp3wide decoded=" << pp_entries.size() << ")\n";
    return 0;
}

struct EvalRow {
    int32_t final_eval;
    int32_t psqt_total;
    int32_t pos_full;
    int32_t psqt_halfka;
    int32_t psqt_threats;
    int32_t psqt_pp3wide;
    int32_t pos_no_threats;
    int32_t pos_no_pp3wide;
    int32_t pos_only_halfka;
    int32_t pos_only_threats;
    int32_t bucket;
    int32_t stm;         // 0=W, 1=B
    int32_t flags;       // bit0=in_check, bit1=has_win_cap(SEE>0), bit2=has_eq_cap(SEE>=0), bit3=flip_valid
    int32_t flip_final;
    int32_t flip_psqt;
    int32_t flip_pos;
};

static int32_t pos_tactical_flags(const Position& pos) {
    int32_t fl = 0;
    if (pos.checkers()) fl |= 1;
    MoveList<LEGAL> moves(pos);
    for (const auto& m : moves) {
        if (pos.capture_stage(m)) {
            if (pos.see_ge(m, Value(1))) fl |= 2;
            if (pos.see_ge(m, Value(0))) fl |= 4;
        }
    }
    return fl;
}

static int cmd_analyze(const std::string& net_path, const std::string& fen_file, const std::string& out_prefix, int nthreads) {
    auto net = load_net(net_path);
    UnscrambledMLP mlp;
    mlp.init(*net);
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    std::cerr << "Analyzing " << N << " FENs on " << nthreads << " threads...\n";

    std::vector<EvalRow> rows(N);
    std::vector<int16_t> contrib_tf(N * L1); // scaled by 32 (1/32 cp)
    std::vector<uint8_t> tf_all(N * L1);
    std::vector<float>   fc0_contrib(N * L2);

    // Per-thread Jacobian accumulators: [bucket=8][persp=2 (0=STM,1=NSTM)][1024]
    struct JAccum {
        double sum_all[LayerStacks][2][L1]{};
        int64_t cnt_all[LayerStacks]{};
        double sum_quiet[LayerStacks][2][L1]{};
        int64_t cnt_quiet[LayerStacks]{};
        double max_abs_parity_err = 0.0;
        double grad_ablate_dot = 0.0, grad_ablate_n1 = 0.0, grad_ablate_n2 = 0.0;
    };
    std::vector<JAccum> jacc(nthreads);

    std::atomic<size_t> next_idx{0};
    auto worker = [&](int tid) {
        auto& ja = jacc[tid];
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        StateInfo st, st_flip;
        Position pos, pos_flip;

        std::array<std::array<i16, L1>, 2> acc_full, acc_noth, acc_nopp, acc_hk, acc_onlyth;
        std::array<uint8_t, L1> tf_u8;
        std::array<float, L1> dpos_dtf;
        std::array<std::array<float, L1>, 2> dpos_dacc;
        std::array<float, L2> fc0_val, dpos_dfc0;

        while (true) {
            size_t i = next_idx.fetch_add(1);
            if (i >= N) break;

            pos.set(fens[i], false, &st);
            int bucket = (pos.count<ALL_PIECES>() - 1) / 4;
            Color stm = pos.side_to_move();

            // Official eval for exact parity verification
            accStack->reset();
            auto [off_psqt, off_pos] = net->evaluate(pos, *accStack, *caches);

            int32_t phk, pth, ppp;
            compute_accumulators_unperm(*mlp.ft_unperm, pos, bucket,
                                        acc_full, acc_noth, acc_nopp, acc_hk, acc_onlyth,
                                        phk, pth, ppp);

            float pos_full_f = mlp.forward_backward(bucket, acc_full, stm, tf_u8, dpos_dtf, dpos_dacc, fc0_val, dpos_dfc0);
            double err = std::abs(double(pos_full_f) - double(off_pos));
            if (err > ja.max_abs_parity_err) ja.max_abs_parity_err = err;

            // Exact branch ablations
            std::array<uint8_t, L1> tf_tmp;
            std::array<float, L1> dummy_f;
            UnscrambledMLP::acc_to_tf(acc_noth, stm, tf_tmp, dummy_f);
            int32_t pos_noth = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
            UnscrambledMLP::acc_to_tf(acc_nopp, stm, tf_tmp, dummy_f);
            int32_t pos_nopp = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
            UnscrambledMLP::acc_to_tf(acc_hk, stm, tf_tmp, dummy_f);
            int32_t pos_hk = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
            UnscrambledMLP::acc_to_tf(acc_onlyth, stm, tf_tmp, dummy_f);
            int32_t pos_onlyth = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));

            // Check analytical gradient against exact single-channel zero-ablation on first 64 positions
            if (i < 64) {
                for (int c = 0; c < int(L1); c += 17) {
                    if (tf_u8[c] == 0) continue;
                    auto tf_mod = tf_u8;
                    tf_mod[c] = 0;
                    float exact_delta = pos_full_f - mlp.forward_from_tf(bucket, tf_mod);
                    float approx_delta = float(tf_u8[c]) * dpos_dtf[c];
                    ja.grad_ablate_dot += double(exact_delta) * double(approx_delta);
                    ja.grad_ablate_n1  += double(exact_delta) * double(exact_delta);
                    ja.grad_ablate_n2  += double(approx_delta) * double(approx_delta);
                }
            }

            int32_t flags = pos_tactical_flags(pos);
            int32_t flip_final = 0, flip_psqt = 0, flip_pos = 0;
            // Turn-flip check (only valid if side NOT to move isn't in check -> i.e. after flip, new opponent king isn't attacked)
            {
                std::string ffen = flip_turn_fen(fens[i]);
                pos_flip.set(ffen, false, &st_flip);
                Square opp_ksq = pos_flip.square<KING>(~pos_flip.side_to_move());
                bool opp_in_check = bool(pos_flip.attackers_to(opp_ksq) & pos_flip.pieces(pos_flip.side_to_move()));
                if (!opp_in_check) {
                    flags |= 8;
                    accStack->reset();
                    auto [fpsqt, fpos] = net->evaluate(pos_flip, *accStack, *caches);
                    flip_psqt = int32_t(fpsqt);
                    flip_pos  = int32_t(fpos);
                    flip_final = sf19_final_from_parts(pos_flip, flip_psqt, flip_pos);
                }
            }

            int32_t psqt_tot = int32_t(off_psqt);
            int32_t pos_tot  = int32_t(off_pos);
            int32_t final_ev = sf19_final_from_parts(pos, psqt_tot, pos_tot);

            rows[i] = {
                final_ev, psqt_tot, pos_tot, phk, pth, ppp,
                pos_noth, pos_nopp, pos_hk, pos_onlyth,
                bucket, int32_t(stm), flags,
                flip_final, flip_psqt, flip_pos
            };

            // Save tf_u8 and contrib_tf (int16 scaled by 32)
            std::memcpy(&tf_all[i * L1], tf_u8.data(), L1);
            int16_t* cptr = &contrib_tf[i * L1];
            for (int c = 0; c < int(L1); ++c) {
                float v = float(tf_u8[c]) * dpos_dtf[c] * 32.0f;
                cptr[c] = int16_t(std::clamp<float>(std::round(v), -32000.0f, 32000.0f));
            }
            float* f0ptr = &fc0_contrib[i * L2];
            for (int k = 0; k < L2; ++k) f0ptr[k] = fc0_val[k] * dpos_dfc0[k];

            // Accumulate per-bucket accumulator Jacobians (non-check, and strictly quiet non-check)
            if (!(flags & 1)) {
                ja.cnt_all[bucket]++;
                for (int p = 0; p < 2; ++p)
                    for (int c = 0; c < int(L1); ++c)
                        ja.sum_all[bucket][p][c] += double(dpos_dacc[p][c]);
                if (!(flags & 2)) { // no winning capture (SEE>0)
                    ja.cnt_quiet[bucket]++;
                    for (int p = 0; p < 2; ++p)
                        for (int c = 0; c < int(L1); ++c)
                            ja.sum_quiet[bucket][p][c] += double(dpos_dacc[p][c]);
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();

    // Merge Jacobians & check parity
    double max_err = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    double J_all[LayerStacks][2][L1]{};
    double J_quiet[LayerStacks][2][L1]{};
    int64_t C_all[LayerStacks]{}, C_quiet[LayerStacks]{};
    for (int t = 0; t < nthreads; ++t) {
        max_err = std::max(max_err, jacc[t].max_abs_parity_err);
        dot += jacc[t].grad_ablate_dot;
        n1  += jacc[t].grad_ablate_n1;
        n2  += jacc[t].grad_ablate_n2;
        for (int b = 0; b < int(LayerStacks); ++b) {
            C_all[b]   += jacc[t].cnt_all[b];
            C_quiet[b] += jacc[t].cnt_quiet[b];
            for (int p = 0; p < 2; ++p)
                for (int c = 0; c < int(L1); ++c) {
                    J_all[b][p][c]   += jacc[t].sum_all[b][p][c];
                    J_quiet[b][p][c] += jacc[t].sum_quiet[b][p][c];
                }
        }
    }
    for (int b = 0; b < int(LayerStacks); ++b) {
        for (int p = 0; p < 2; ++p)
            for (int c = 0; c < int(L1); ++c) {
                if (C_all[b] > 0)   J_all[b][p][c]   /= double(C_all[b]);
                if (C_quiet[b] > 0) J_quiet[b][p][c] /= double(C_quiet[b]);
            }
    }
    double grad_cos = dot / std::sqrt(std::max(1e-12, n1 * n2));
    std::cerr << "Parity check: max |float_pos - official_pos| = " << max_err << " cp\n";
    std::cerr << "Gradient vs exact single-channel zero-ablation cosine = " << grad_cos << "\n";

    auto write_bin = [&](const std::string& suffix, const void* data, size_t bytes) {
        std::ofstream ofs(out_prefix + suffix, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data), bytes);
        if (!ofs) { std::cerr << "Write failed: " << out_prefix + suffix << "\n"; std::exit(1); }
    };
    write_bin("_rows.i32", rows.data(), rows.size() * sizeof(EvalRow));
    write_bin("_contrib_tf.i16", contrib_tf.data(), contrib_tf.size() * sizeof(int16_t));
    write_bin("_tf.u8", tf_all.data(), tf_all.size());
    write_bin("_fc0_contrib.f32", fc0_contrib.data(), fc0_contrib.size() * sizeof(float));
    write_bin("_J_all.f64", J_all, sizeof(J_all));
    write_bin("_J_quiet.f64", J_quiet, sizeof(J_quiet));
    write_bin("_J_counts.i64", C_quiet, sizeof(C_quiet));
    std::cerr << "Wrote analysis outputs with prefix: " << out_prefix << "\n";
    return 0;
}

static int cmd_ablate_channels(const std::string& net_path, const std::string& fen_file,
                               const std::string& chan_csv, const std::string& out_bin, int nthreads) {
    auto net = load_net(net_path);
    UnscrambledMLP mlp;
    mlp.init(*net);
    auto fens = read_fens(fen_file);
    std::vector<int> chans;
    {
        std::stringstream ss(chan_csv);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) chans.push_back(std::stoi(tok));
    }
    size_t N = fens.size(), K = chans.size();
    std::vector<float> deltas(N * K, 0.0f);
    std::atomic<size_t> next_idx{0};
    auto worker = [&]() {
        StateInfo st;
        Position pos;
        std::array<std::array<i16, L1>, 2> acc_full, a1, a2, a3, a4;
        std::array<uint8_t, L1> tf_u8;
        std::array<float, L1> dummy;
        while (true) {
            size_t i = next_idx.fetch_add(1);
            if (i >= N) break;
            pos.set(fens[i], false, &st);
            int bucket = (pos.count<ALL_PIECES>() - 1) / 4;
            Color stm = pos.side_to_move();
            int32_t p1, p2, p3;
            compute_accumulators_unperm(*mlp.ft_unperm, pos, bucket, acc_full, a1, a2, a3, a4, p1, p2, p3);
            UnscrambledMLP::acc_to_tf(acc_full, stm, tf_u8, dummy);
            float base = mlp.forward_from_tf(bucket, tf_u8);
            for (size_t k = 0; k < K; ++k) {
                int ch = chans[k]; // 0..511 means ablate BOTH STM(ch) and NSTM(512+ch) separately? Use exact 0..1023!
                if (ch >= 0 && ch < int(L1)) {
                    if (tf_u8[ch] == 0) { deltas[i * K + k] = 0.0f; continue; }
                    uint8_t orig = tf_u8[ch];
                    tf_u8[ch] = 0;
                    float mod = mlp.forward_from_tf(bucket, tf_u8);
                    tf_u8[ch] = orig;
                    deltas[i * K + k] = base - mod;
                } else if (ch >= 1024 && ch < 1536) {
                    // Paired symmetric channel: ablate BOTH STM(c) and NSTM(512+c)
                    int c = ch - 1024;
                    uint8_t o0 = tf_u8[c], o1 = tf_u8[512 + c];
                    if (o0 == 0 && o1 == 0) { deltas[i * K + k] = 0.0f; continue; }
                    tf_u8[c] = 0; tf_u8[512 + c] = 0;
                    float mod = mlp.forward_from_tf(bucket, tf_u8);
                    tf_u8[c] = o0; tf_u8[512 + c] = o1;
                    deltas[i * K + k] = base - mod;
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(deltas.data()), deltas.size() * sizeof(float));
    std::cerr << "Wrote exact channel ablations (" << N << " x " << K << ") to " << out_bin << "\n";
    return 0;
}

static std::string move_to_uci(Move m) {
    auto sq_s = [](Square s) {
        std::string r(2, 'a');
        r[0] = char('a' + file_of(s));
        r[1] = char('1' + rank_of(s));
        return r;
    };
    std::string u = sq_s(m.from_sq()) + sq_s(m.to_sq());
    if (m.type_of() == PROMOTION) {
        const char* p = "  nbrq";
        u.push_back(p[m.promotion_type()]);
    }
    return u;
}

static int cmd_quiet_children(const std::string& net_path, const std::string& fen_file,
                              int max_parents, const std::string& out_prefix) {
    auto net = load_net(net_path);
    UnscrambledMLP mlp;
    mlp.init(*net);
    auto fens = read_fens(fen_file);

    std::ofstream f_fens(out_prefix + "_fens.txt");
    std::ofstream f_meta(out_prefix + "_meta.tsv");
    f_meta << "row_idx\tparent_id\tis_parent\tmove_uci\tstm\tbucket\tsf19_final_wpov\tsf19_psqt_hk_wpov\tsf19_psqt_th_wpov\tsf19_psqt_pp_wpov\tsf19_pos_full_wpov\tsf19_pos_noth_wpov\tsf19_pos_nopp_wpov\tsf19_pos_hk_wpov\n";

    AccumulatorStack accStack;
    AccumulatorCaches caches(*net);
    StateInfo st, st2;
    Position pos;
    std::array<std::array<i16, L1>, 2> acc_full, acc_noth, acc_nopp, acc_hk, acc_onlyth;
    std::array<uint8_t, L1> tf_tmp;
    std::array<float, L1> dummy_f;

    int parent_cnt = 0;
    int row_idx = 0;

    auto eval_and_write = [&](const Position& p, int pid, int is_par, const std::string& uci) {
        int bucket = (p.count<ALL_PIECES>() - 1) / 4;
        Color stm = p.side_to_move();
        int sign = (stm == WHITE) ? 1 : -1;
        accStack.reset();
        auto [off_psqt, off_pos] = net->evaluate(p, accStack, caches);
        int32_t phk, pth, ppp;
        compute_accumulators_unperm(*mlp.ft_unperm, p, bucket,
                                    acc_full, acc_noth, acc_nopp, acc_hk, acc_onlyth,
                                    phk, pth, ppp);
        UnscrambledMLP::acc_to_tf(acc_noth, stm, tf_tmp, dummy_f);
        int32_t pos_noth = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
        UnscrambledMLP::acc_to_tf(acc_nopp, stm, tf_tmp, dummy_f);
        int32_t pos_nopp = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
        UnscrambledMLP::acc_to_tf(acc_hk, stm, tf_tmp, dummy_f);
        int32_t pos_hk = int32_t(std::lround(mlp.forward_from_tf(bucket, tf_tmp)));
        int32_t final_ev = sf19_final_from_parts(p, int32_t(off_psqt), int32_t(off_pos));

        f_fens << p.fen() << "\n";
        f_meta << row_idx++ << "\t" << pid << "\t" << is_par << "\t" << uci << "\t"
               << (stm == WHITE ? 0 : 1) << "\t" << bucket << "\t"
               << (sign * final_ev) << "\t"
               << (sign * phk) << "\t" << (sign * pth) << "\t" << (sign * ppp) << "\t"
               << (sign * int32_t(off_pos)) << "\t"
               << (sign * pos_noth) << "\t" << (sign * pos_nopp) << "\t" << (sign * pos_hk) << "\n";
    };

    for (size_t i = 0; i < fens.size() && parent_cnt < max_parents; ++i) {
        pos.set(fens[i], false, &st);
        int32_t fl = pos_tactical_flags(pos);
        if (fl & 3) continue; // skip in-check or winning-capture parent

        // Collect quiet non-check, non-blunder (SEE >= 0) moves
        std::vector<Move> quiet_moves;
        MoveList<LEGAL> moves(pos);
        for (const auto& m : moves) {
            if (pos.capture_stage(m)) continue;
            if (pos.gives_check(m)) continue;
            if (!pos.see_ge(m, Value(0))) continue;
            quiet_moves.push_back(m);
        }
        if (quiet_moves.size() < 4) continue;

        int pid = parent_cnt++;
        eval_and_write(pos, pid, 1, "ROOT");
        for (Move m : quiet_moves) {
            pos.do_move(m, st2);
            // Also require child not to leave a winning capture immediately? Keep all quiet children so we see both!
            eval_and_write(pos, pid, 0, move_to_uci(m));
            pos.undo_move(m);
        }
    }
    std::cerr << "Generated " << parent_cnt << " quiet parents (" << row_idx << " total rows) -> " << out_prefix << "\n";
    return 0;
}

static int cmd_eval_fast(const std::string& net_path, const std::string& fen_file, const std::string& out_bin, int nthreads) {
    auto net = load_net(net_path);
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    std::cerr << "Fast-evaluating " << N << " FENs with official SF19 on " << nthreads << " threads...\n";
    // 8 int32s per FEN: [final_eval, psqt, pos, bucket, stm, flags, flip_final, 0]
    std::vector<int32_t> out(N * 8, 0);
    std::atomic<size_t> next_idx{0};
    auto worker = [&]() {
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        StateInfo st, st_flip;
        Position pos, pos_flip;
        while (true) {
            size_t i = next_idx.fetch_add(1);
            if (i >= N) break;
            pos.set(fens[i], false, &st);
            int bucket = (pos.count<ALL_PIECES>() - 1) / 4;
            Color stm = pos.side_to_move();
            accStack->reset();
            auto [psqt, posv] = net->evaluate(pos, *accStack, *caches);
            int32_t final_ev = sf19_final_from_parts(pos, int32_t(psqt), int32_t(posv));
            int32_t flags = pos_tactical_flags(pos);
            int32_t flip_ev = 0;
            if (!(flags & 1)) {
                std::string ffen = flip_turn_fen(fens[i]);
                pos_flip.set(ffen, false, &st_flip);
                Square opp_ksq = pos_flip.square<KING>(~pos_flip.side_to_move());
                if (!(pos_flip.attackers_to(opp_ksq) & pos_flip.pieces(pos_flip.side_to_move()))) {
                    flags |= 8;
                    accStack->reset();
                    auto [fp, fpos] = net->evaluate(pos_flip, *accStack, *caches);
                    flip_ev = sf19_final_from_parts(pos_flip, int32_t(fp), int32_t(fpos));
                }
            }
            out[i*8 + 0] = final_ev;
            out[i*8 + 1] = int32_t(psqt);
            out[i*8 + 2] = int32_t(posv);
            out[i*8 + 3] = bucket;
            out[i*8 + 4] = int32_t(stm);
            out[i*8 + 5] = flags;
            out[i*8 + 6] = flip_ev;
            out[i*8 + 7] = 0;
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int32_t));
    std::cerr << "Wrote fast SF19 evals (" << N << " x 8 i32) -> " << out_bin << "\n";
    return 0;
}

int main(int argc, char** argv) {
    Attacks::init();
    Position::init();
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  mech_inspector dump <net> <out_dir>\n"
                  << "  mech_inspector analyze <net> <fens_file> <out_prefix> [threads=4]\n"
                  << "  mech_inspector eval_fast <net> <fens_file> <out_bin> [threads=4]\n"
                  << "  mech_inspector ablate <net> <fens_file> <channels_csv> <out_bin> [threads=4]\n"
                  << "  mech_inspector quiet_children <net> <fens_file> <max_parents> <out_prefix>\n";
        return 1;
    }
    std::string cmd = argv[1];
    if (cmd == "dump" && argc >= 4) return cmd_dump(argv[2], argv[3]);
    if (cmd == "analyze" && argc >= 5) return cmd_analyze(argv[2], argv[3], argv[4], argc >= 6 ? std::stoi(argv[5]) : 4);
    if (cmd == "eval_fast" && argc >= 5) return cmd_eval_fast(argv[2], argv[3], argv[4], argc >= 6 ? std::stoi(argv[5]) : 4);
    if (cmd == "ablate" && argc >= 6) return cmd_ablate_channels(argv[2], argv[3], argv[4], argv[5], argc >= 7 ? std::stoi(argv[6]) : 4);
    if (cmd == "quiet_children" && argc >= 6) return cmd_quiet_children(argv[2], argv[3], std::stoi(argv[4]), argv[5]);
    std::cerr << "Invalid command or args\n";
    return 1;
}
