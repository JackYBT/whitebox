// sf19_tool.cpp — Fast exact Stockfish 19 (SFNNv16) inspector, batch oracle, and causal ablation tool.
// Links against pristine official sf_19 (edb0d9db) object files without modifying sf19-src/.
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
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "attacks.h"
#include "bitboard.h"
#include "evaluate.h"
#include "misc.h"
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

static std::unique_ptr<Network> load_sf19_network(const std::string& net_path) {
    auto net = std::make_unique<Network>();
    std::ifstream ifs(net_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "ERROR: cannot open net: " << net_path << "\n";
        std::exit(1);
    }
    auto desc = net->load(ifs);
    if (!desc.has_value()) {
        std::cerr << "ERROR: failed to load SF19 net: " << net_path << "\n";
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
        // Support plain FEN or tab-separated where FEN is col 0 or col 1
        auto tab = line.find('\t');
        if (tab != std::string::npos) {
            std::string c0 = line.substr(0, tab);
            if (c0.find('/') != std::string::npos) line = c0;
            else {
                auto tab2 = line.find('\t', tab + 1);
                line = line.substr(tab + 1, tab2 == std::string::npos ? std::string::npos : tab2 - tab - 1);
            }
        }
        // Trim trailing \r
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

struct DecomposedEval {
    int32_t psqt;
    int32_t pos;
    int32_t raw;
    int32_t final_eval;
    int32_t bucket;
    int32_t psqt_halfka;
    int32_t psqt_threats;
    int32_t psqt_pp3wide;
    int32_t flip_valid;
    int32_t flip_psqt;
    int32_t flip_pos;
    int32_t flip_raw;
    int32_t flip_final;
    int32_t pos_no_threats;
    int32_t pos_no_pp3wide;
    int32_t pos_only_halfka;
};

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

static void compute_accumulators_split(
    const FeatureTransformer& ft,
    const Position& pos,
    int bucket,
    std::array<std::array<i16, L1>, 2>& acc_full,
    std::array<std::array<i16, L1>, 2>& acc_no_threats,
    std::array<std::array<i16, L1>, 2>& acc_no_pp3wide,
    std::array<std::array<i16, L1>, 2>& acc_only_halfka,
    int32_t& psqt_halfka_out,
    int32_t& psqt_threats_out,
    int32_t& psqt_pp3wide_out)
{
    int32_t phk[2] = {0, 0}, pth[2] = {0, 0}, ppp[2] = {0, 0};

    for (Color p : {WHITE, BLACK}) {
        // 1. HalfKAv2_hm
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

        // 2. FullThreats
        std::array<i16, L1> a_th{};
        Features::FullThreats::IndexList th_list;
        Features::FullThreats::append_active_indices(p, pos, th_list);
        for (int i = 0; i < th_list.ssize(); ++i) {
            IndexType idx = th_list[i];
            const i8* w = &ft.threatAndPpWeights[idx * L1];
            for (IndexType j = 0; j < L1; ++j) a_th[j] += w[j];
            pth[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bucket];
        }

        // 3. PP_3Wide
        std::array<i16, L1> a_pp{};
        Features::PP_3Wide::IndexList pp_list;
        Features::PP_3Wide::append_active_indices(p, pos, pp_list);
        for (int i = 0; i < pp_list.ssize(); ++i) {
            IndexType idx = pp_list[i]; // already includes IndexBase
            const i8* w = &ft.threatAndPpWeights[idx * L1];
            for (IndexType j = 0; j < L1; ++j) a_pp[j] += w[j];
            ppp[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bucket];
        }

        for (IndexType j = 0; j < L1; ++j) {
            acc_only_halfka[p][j] = a_hk[j];
            acc_no_threats[p][j]  = i16(a_hk[j] + a_pp[j]);
            acc_no_pp3wide[p][j]  = i16(a_hk[j] + a_th[j]);
            acc_full[p][j]        = i16(a_hk[j] + a_th[j] + a_pp[j]);
        }
    }

    Color stm = pos.side_to_move();
    Color nstm = ~stm;
    psqt_halfka_out  = ((phk[stm] - phk[nstm]) / 2) / OutputScale;
    psqt_threats_out = ((pth[stm] - pth[nstm]) / 2) / OutputScale;
    psqt_pp3wide_out = ((ppp[stm] - ppp[nstm]) / 2) / OutputScale;
}

static int32_t propagate_from_acc(
    const Network& net,
    int bucket,
    Color stm,
    const std::array<std::array<i16, L1>, 2>& acc,
    const std::vector<int>* zero_mask_1024 = nullptr)
{
    alignas(CacheLineSize) TransformedFeatureType tf[FeatureTransformer::BufferSize];
    NNZInfo<L1> nnzInfo;
    const Color perspectives[2] = {stm, ~stm};
    for (IndexType p = 0; p < 2; ++p)
        FeatureTransformer::transform_perspective(acc[perspectives[p]], tf, p, nnzInfo);

    if (zero_mask_1024 && !zero_mask_1024->empty()) {
        for (int idx : *zero_mask_1024) {
            if (idx >= 0 && idx < int(L1)) tf[idx] = 0;
        }
        std::memset(nnzInfo.bitset, 0xFF, sizeof(nnzInfo.bitset));
    }
    return net.network[bucket].propagate(tf, nnzInfo) / OutputScale;
}

// Compute exact transformedFeatures[1024] + psqt + pos using official Stockfish path
static void eval_official_with_tf(
    const Network& net,
    const Position& pos,
    AccumulatorStack& accStack,
    AccumulatorCaches& caches,
    TransformedFeatureType* tf_out,
    int32_t& psqt_out,
    int32_t& pos_out,
    int32_t& bucket_out)
{
    accStack.reset();
    NNZInfo<L1> nnzInfo;
    bucket_out = (pos.count<ALL_PIECES>() - 1) / 4;
    i32 raw_psqt = net.featureTransformer.transform(pos, accStack, caches, tf_out, bucket_out, nnzInfo);
    i32 raw_pos  = net.network[bucket_out].propagate(tf_out, nnzInfo);
    psqt_out = raw_psqt / OutputScale;
    pos_out  = raw_pos / OutputScale;
}

static int cmd_dump(const std::string& net_path, const std::string& out_dir) {
    auto net = load_sf19_network(net_path);
    std::filesystem::create_directories(out_dir);

    auto write_bin = [&](const std::string& name, const void* data, size_t bytes) {
        std::ofstream ofs(out_dir + "/" + name, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(data), bytes);
        if (!ofs) { std::cerr << "Write failed: " << name << "\n"; std::exit(1); }
    };

    // Unpermute copy of FeatureTransformer
    auto ft_copy = std::make_unique<FeatureTransformer>(net->featureTransformer);
    ft_copy->unpermute_weights();

    write_bin("ft_biases.i16", ft_copy->biases.data(), ft_copy->biases.size() * sizeof(BiasType));
    write_bin("psqt_halfka.i32", ft_copy->psqtWeights.data(), ft_copy->psqtWeights.size() * sizeof(PSQTWeightType));
    write_bin("psqt_threats.i32", ft_copy->threatPsqtData(), FeatureTransformer::ThreatPsqtWeightSize * sizeof(PSQTWeightType));
    write_bin("psqt_pp3wide.i32", ft_copy->pawnPairPsqtData(), FeatureTransformer::PairPsqtWeightSize * sizeof(PSQTWeightType));
    write_bin("ft_weights.i16", ft_copy->weights.data(), ft_copy->weights.size() * sizeof(WeightType));
    write_bin("ft_threat_weights.i8", ft_copy->threatWeightData(), FeatureTransformer::ThreatWeightSize * sizeof(ThreatWeightType));
    write_bin("ft_pp3wide_weights.i8", ft_copy->pawnPairWeightData(), FeatureTransformer::PairWeightSize * sizeof(ThreatWeightType));

    // Unscrambled FC layers across 8 LayerStacks
    std::vector<i8>  fc0_w(LayerStacks * L2 * L1);
    std::vector<i32> fc0_b(LayerStacks * L2);
    std::vector<i8>  fc1_w(LayerStacks * L3 * (L2 * 2));
    std::vector<i32> fc1_b(LayerStacks * L3);
    std::vector<i8>  fc2_w(LayerStacks * 1 * (L2 * 2 + L3 * 2));
    std::vector<i32> fc2_b(LayerStacks * 1);

    for (IndexType b = 0; b < LayerStacks; ++b) {
        const auto& arch = net->network[b];
        for (IndexType i = 0; i < L2; ++i) fc0_b[b * L2 + i] = arch.fc_0.biases[i];
        for (IndexType i = 0; i < L2 * L1; ++i)
            fc0_w[b * L2 * L1 + i] = arch.fc_0.weights[decltype(arch.fc_0)::get_weight_index(i)];

        for (IndexType i = 0; i < L3; ++i) fc1_b[b * L3 + i] = arch.fc_1.biases[i];
        for (IndexType i = 0; i < L3 * (L2 * 2); ++i)
            fc1_w[b * L3 * (L2 * 2) + i] = arch.fc_1.weights[decltype(arch.fc_1)::get_weight_index(i)];

        fc2_b[b] = arch.fc_2.biases[0];
        for (IndexType i = 0; i < (L2 * 2 + L3 * 2); ++i)
            fc2_w[b * (L2 * 2 + L3 * 2) + i] = arch.fc_2.weights[decltype(arch.fc_2)::get_weight_index(i)];
    }

    write_bin("fc0_w.i8", fc0_w.data(), fc0_w.size());
    write_bin("fc0_b.i32", fc0_b.data(), fc0_b.size() * sizeof(i32));
    write_bin("fc1_w.i8", fc1_w.data(), fc1_w.size());
    write_bin("fc1_b.i32", fc1_b.data(), fc1_b.size() * sizeof(i32));
    write_bin("fc2_w.i8", fc2_w.data(), fc2_w.size());
    write_bin("fc2_b.i32", fc2_b.data(), fc2_b.size() * sizeof(i32));

    // Export exact FullThreats feature decoding table (orientation=0: WHITE persp, ksq=SQ_A1)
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
                    if (idx < Features::FullThreats::Dimensions) {
                        th_entries.push_back({int32_t(idx), int8_t(attkr), int8_t(attkd), int8_t(from), int8_t(to)});
                    }
                }
            }
        }
    }
    write_bin("threat_decode.bin", th_entries.data(), th_entries.size() * sizeof(ThreatEntry));

    // Export exact PP_3Wide feature decoding table (orientation=0: WHITE persp, ksq=SQ_A1)
    struct PPEntry { int32_t idx; int8_t colA, sqA, colB, sqB; };
    std::vector<PPEntry> pp_entries;
    for (int idA = 0; idA < 96; ++idA) {
        Color cA = Color(idA / 48);
        Square sA = Square(SQ_A2 + (idA % 48));
        Bitboard band = pawn_pair_bb(sA);
        for (int idB = idA + 1; idB < 96; ++idB) {
            Color cB = Color(idB / 48);
            Square sB = Square(SQ_A2 + (idB % 48));
            if (!(band & sB)) continue;
            IndexType idx = Features::PP_3Wide::make_index(WHITE, cA, sA, sB, cB, SQ_A1) - Features::PP_3Wide::IndexBase;
            pp_entries.push_back({int32_t(idx), int8_t(cA), int8_t(sA), int8_t(cB), int8_t(sB)});
        }
    }
    write_bin("pp3wide_decode.bin", pp_entries.data(), pp_entries.size() * sizeof(PPEntry));

    std::cerr << "Dumped SF19 weights to " << out_dir
              << " (threat_entries=" << th_entries.size()
              << ", pp3wide_entries=" << pp_entries.size() << ")\n";
    return 0;
}

static int cmd_eval(const std::string& net_path, const std::string& fen_file,
                    const std::string& out_bin, int nthreads) {
    auto net = load_sf19_network(net_path);
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    std::vector<DecomposedEval> out(N);
    nthreads = std::max(1, std::min(nthreads, 4));
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        alignas(CacheLineSize) TransformedFeatureType tf[FeatureTransformer::BufferSize];

        while (true) {
            size_t start = cursor.fetch_add(256);
            if (start >= N) break;
            size_t end = std::min(N, start + 256);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                DecomposedEval r{};
                if (pos.checkers()) {
                    r.bucket = -1;
                    out[i] = r;
                    continue;
                }
                eval_official_with_tf(*net, pos, *accStack, *caches, tf, r.psqt, r.pos, r.bucket);
                r.raw = r.psqt + r.pos;
                r.final_eval = sf19_final_from_parts(pos, r.psqt, r.pos);

                // Split stream evaluation
                std::array<std::array<i16, L1>, 2> a_full, a_noth, a_nopp, a_onlyhk;
                compute_accumulators_split(net->featureTransformer, pos, r.bucket,
                                           a_full, a_noth, a_nopp, a_onlyhk,
                                           r.psqt_halfka, r.psqt_threats, r.psqt_pp3wide);
                r.pos_no_threats  = propagate_from_acc(*net, r.bucket, pos.side_to_move(), a_noth);
                r.pos_no_pp3wide  = propagate_from_acc(*net, r.bucket, pos.side_to_move(), a_nopp);
                r.pos_only_halfka = propagate_from_acc(*net, r.bucket, pos.side_to_move(), a_onlyhk);

                // Exact turn flip check (only valid if opponent king isn't attacked by current stm)
                Color opp = ~pos.side_to_move();
                if (!pos.attackers_to(pos.square<KING>(opp), pos.pieces()) ||
                    !(pos.attackers_to(pos.square<KING>(opp), pos.pieces()) & pos.pieces(pos.side_to_move()))) {
                    Position fpos;
                    StateInfo fst;
                    fpos.set(flip_turn_fen(fens[i]), false, &fst);
                    if (!fpos.checkers()) {
                        int32_t fbk = 0;
                        eval_official_with_tf(*net, fpos, *accStack, *caches, tf, r.flip_psqt, r.flip_pos, fbk);
                        r.flip_valid = 1;
                        r.flip_raw = r.flip_psqt + r.flip_pos;
                        r.flip_final = sf19_final_from_parts(fpos, r.flip_psqt, r.flip_pos);
                    }
                }
                out[i] = r;
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(DecomposedEval));
    std::cerr << "Evaluated " << N << " FENs -> " << out_bin << "\n";
    return 0;
}

static int cmd_acts(const std::string& net_path, const std::string& fen_file,
                    const std::string& out_prefix, int nthreads) {
    auto net = load_sf19_network(net_path);
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    std::vector<u8> acts(N * L1, 0);
    std::vector<int32_t> meta(N * 4, 0);
    nthreads = std::max(1, std::min(nthreads, 4));
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        alignas(CacheLineSize) TransformedFeatureType tf[FeatureTransformer::BufferSize];
        while (true) {
            size_t start = cursor.fetch_add(256);
            if (start >= N) break;
            size_t end = std::min(N, start + 256);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                if (pos.checkers()) { meta[i*4+3] = -1; continue; }
                int32_t psqt, pv, bk;
                eval_official_with_tf(*net, pos, *accStack, *caches, tf, psqt, pv, bk);
                std::memcpy(&acts[i * L1], tf, L1);
                meta[i*4 + 0] = psqt;
                meta[i*4 + 1] = pv;
                meta[i*4 + 2] = psqt + pv;
                meta[i*4 + 3] = bk;
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    {
        std::ofstream ofs(out_prefix + "_acts.u8", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(acts.data()), acts.size());
    }
    {
        std::ofstream ofs(out_prefix + "_meta.i32", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(meta.data()), meta.size() * sizeof(int32_t));
    }
    std::cerr << "Extracted L1 acts for " << N << " FENs -> " << out_prefix << "_{acts.u8,meta.i32}\n";
    return 0;
}

static void shuffle_network(Network& net, uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto& ft = net.featureTransformer;
    // Shuffle each weight tensor's elements independently (standard marginal-preserving null)
    std::shuffle(ft.weights.begin(), ft.weights.end(), rng);
    std::shuffle(ft.threatAndPpWeights.begin(), ft.threatAndPpWeights.end(), rng);
    std::shuffle(ft.psqtWeights.begin(), ft.psqtWeights.end(), rng);
    std::shuffle(ft.threatAndPpPsqtWeights.begin(), ft.threatAndPpPsqtWeights.end(), rng);
    for (IndexType b = 0; b < LayerStacks; ++b) {
        auto& arch = net.network[b];
        std::shuffle(arch.fc_0.weights, arch.fc_0.weights + L2 * decltype(arch.fc_0)::PaddedInputDimensions, rng);
        std::shuffle(arch.fc_1.weights, arch.fc_1.weights + L3 * decltype(arch.fc_1)::PaddedInputDimensions, rng);
        std::shuffle(arch.fc_2.weights, arch.fc_2.weights + 1 * decltype(arch.fc_2)::PaddedInputDimensions, rng);
    }
}

static bool is_cheaper_enemy_threat_idx(const std::vector<uint8_t>& is_cheaper_lut, IndexType idx) {
    return idx < is_cheaper_lut.size() && is_cheaper_lut[idx] != 0;
}

static std::vector<uint8_t> build_cheaper_threat_lut() {
    std::vector<uint8_t> lut(Features::FullThreats::Dimensions, 0);
    constexpr int PV[PIECE_TYPE_NB] = {0, 1, 3, 3, 5, 9, 100, 0};
    const Piece all_pcs[12] = {W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
                               B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING};
    for (Piece attkr : all_pcs) {
        PieceType pt1 = type_of(attkr);
        if (pt1 == KING) continue;
        for (Square from = SQ_A1; from <= SQ_H8; ++from) {
            if (pt1 == PAWN && (from < SQ_A2 || from > SQ_H7)) continue;
            Bitboard att = (pt1 == PAWN) ? Attacks::PseudoAttacks[color_of(attkr)][from]
                                         : Attacks::PseudoAttacks[pt1][from];
            while (att) {
                Square to = pop_lsb(att);
                for (Piece attkd : all_pcs) {
                    if (color_of(attkr) == color_of(attkd)) continue; // enemy attacks only
                    PieceType pt2 = type_of(attkd);
                    if (PV[pt1] >= PV[pt2]) continue; // strictly cheaper attacker
                    IndexType idx = Features::FullThreats::make_index(WHITE, attkr, from, to, attkd, SQ_A1);
                    if (idx < Features::FullThreats::Dimensions) lut[idx] = 1;
                }
            }
        }
    }
    return lut;
}

struct BoardAttMaps {
    Bitboard all[2] = {0, 0};
    Bitboard by2[2] = {0, 0};
    Bitboard ov[2]  = {0, 0};
    Bitboard hang[2]= {0, 0};
};

static BoardAttMaps compute_board_att_maps(const Position& pos) {
    BoardAttMaps m;
    const Bitboard occ = pos.pieces();
    for (Color c : {WHITE, BLACK}) {
        const Bitboard pawns = pos.pieces(c, PAWN);
        const Bitboard p1 = (c == WHITE) ? shift(pawns, NORTH_WEST) : shift(pawns, SOUTH_WEST);
        const Bitboard p2 = (c == WHITE) ? shift(pawns, NORTH_EAST) : shift(pawns, SOUTH_EAST);
        m.all[c] = p1 | p2;
        m.by2[c] = p1 & p2;
        const Bitboard ka = Attacks::attacks_bb<KING>(pos.square<KING>(c));
        m.by2[c] |= m.all[c] & ka;
        m.all[c] |= ka;
        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            Bitboard bb = pos.pieces(c, pt);
            while (bb) {
                Bitboard a = Attacks::attacks_bb(pt, pop_lsb(bb), occ);
                m.by2[c] |= m.all[c] & a;
                m.all[c] |= a;
            }
        }
    }
    for (Color c : {WHITE, BLACK}) {
        m.ov[c]   = m.by2[c] & ~m.by2[~c];
        m.hang[c] = m.all[c] & ~m.all[~c];
    }
    return m;
}

template<typename OmitPred>
static void append_filtered_full_threats(Color perspective, const Position& pos,
                                         Features::FullThreats::IndexList& active,
                                         OmitPred&& should_omit) {
    const Square   ksq                = pos.square<KING>(perspective);
    const Bitboard occupied           = pos.pieces();
    const Bitboard pawnTargets        = pos.pieces(KNIGHT, ROOK);
    const Bitboard minorSliderTargets = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK);
    const Bitboard queenTargets       = pos.pieces(PAWN, KNIGHT, BISHOP, ROOK, QUEEN);

    auto process_pawn = [&](Color c, Direction attkDir) {
        const Bitboard cPawns  = pos.pieces(c, PAWN);
        Bitboard       attacks = shift(cPawns, attkDir) & pawnTargets;
        while (attacks) {
            Square to       = pop_lsb(attacks);
            Square from     = to - attkDir;
            Piece  attacked = pos.piece_on(to);
            Piece  attacker = make_piece(c, PAWN);
            if (should_omit(attacker, from, to, attacked)) continue;
            IndexType index = Features::FullThreats::make_index(perspective, attacker, from, to, attacked, ksq);
            active.push_back_if_lt(index, Features::FullThreats::Dimensions);
        }
    };
    process_pawn(WHITE, NORTH_EAST);
    process_pawn(WHITE, NORTH_WEST);
    process_pawn(BLACK, SOUTH_WEST);
    process_pawn(BLACK, SOUTH_EAST);

    for (Color c : {WHITE, BLACK}) {
        for (PieceType pt = KNIGHT; pt < KING; ++pt) {
            Piece    attacker = make_piece(c, pt);
            Bitboard bb       = pos.pieces(c, pt);
            Bitboard targets  = (pt == KNIGHT || pt == QUEEN) ? queenTargets : minorSliderTargets;
            while (bb) {
                Square   from    = pop_lsb(bb);
                Bitboard attacks = Attacks::attacks_bb(pt, from, occupied) & targets;
                while (attacks) {
                    Square to       = pop_lsb(attacks);
                    Piece  attacked = pos.piece_on(to);
                    if (should_omit(attacker, from, to, attacked)) continue;
                    IndexType index = Features::FullThreats::make_index(perspective, attacker, from, to, attacked, ksq);
                    active.push_back_if_lt(index, Features::FullThreats::Dimensions);
                }
            }
        }
    }
}

static bool is_predicate_threat_mode(const std::string& mode) {
    return mode == "threats_cheaper_exact" || mode == "threats_ov" || mode == "threats_s1"
        || mode == "threats_d4" || mode == "threats_d4_nohang"
        || mode == "threats_d4_l1" || mode == "threats_s1_l1" || mode == "threats_ov_l1"
        || mode == "threats_cheaper_exact_l1" || mode == "threats_d4_nohang_l1"
        || mode == "threats_enemy_all"
        || mode == "threats_edge_cheaper" || mode == "threats_edge_d4" || mode == "threats_edge_all";
}

static int cmd_ablate(const std::string& net_path, const std::string& fen_file,
                      const std::string& mask_file, const std::string& out_bin,
                      const std::string& mode, uint64_t shuffle_seed, int nthreads) {
    auto net = load_sf19_network(net_path);
    if (shuffle_seed > 0) {
        shuffle_network(*net, shuffle_seed);
        std::cerr << "Applied shuffled-weight null seed=" << shuffle_seed << "\n";
    }
    auto fens = read_fens(fen_file);
    std::vector<int> mask1024;
    std::vector<uint8_t> edge_chan_mask(L1, 0);
    bool is_edge = (mode == "threats_edge_cheaper" || mode == "threats_edge_d4" || mode == "threats_edge_all");
    bool use_l1 = (mode == "paired" || mode == "raw1024" || mode == "threats_cheaper_l1" || mode == "threats_all_l1"
                   || (mode.size() > 3 && mode.substr(mode.size() - 3) == "_l1"));
    if ((use_l1 || is_edge) && mask_file != "NONE") {
        std::ifstream mfs(mask_file);
        int ch;
        while (mfs >> ch) {
            if (is_edge) {
                if (ch >= 0 && ch < int(L1 / 2)) {
                    edge_chan_mask[ch] = 1;
                    edge_chan_mask[ch + int(L1 / 2)] = 1;
                }
            } else if (mode == "raw1024") {
                if (ch >= 0 && ch < int(L1)) mask1024.push_back(ch);
            } else {
                if (ch >= 0 && ch < int(L1 / 2)) {
                    mask1024.push_back(ch);
                    mask1024.push_back(ch + int(L1 / 2));
                }
            }
        }
    }
    std::vector<uint8_t> cheaper_lut;
    if (mode == "threats_cheaper" || mode == "threats_cheaper_l1")
        cheaper_lut = build_cheaper_threat_lut();

    size_t N = fens.size();
    std::vector<int32_t> out(N * 6, 0); // full_psqt, full_pos, full_raw, abl_psqt, abl_pos, abl_raw
    nthreads = std::max(1, std::min(nthreads, 4));
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        alignas(CacheLineSize) TransformedFeatureType tf[FeatureTransformer::BufferSize];
        const auto& ft = net->featureTransformer;
        constexpr int PV[PIECE_TYPE_NB] = {0, 1, 3, 3, 5, 9, 100, 0};
        while (true) {
            size_t start = cursor.fetch_add(256);
            if (start >= N) break;
            size_t end = std::min(N, start + 256);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                if (pos.checkers()) continue;
                int32_t fp, fv, bk;
                eval_official_with_tf(*net, pos, *accStack, *caches, tf, fp, fv, bk);
                int32_t ap = fp, av = fv;

                if (mode == "paired" || mode == "raw1024") {
                    for (int idx : mask1024) tf[idx] = 0;
                    NNZInfo<L1> nnzInfo;
                    std::memset(nnzInfo.bitset, 0xFF, sizeof(nnzInfo.bitset));
                    av = net->network[bk].propagate(tf, nnzInfo) / OutputScale;
                } else if (is_predicate_threat_mode(mode)) {
                    const BoardAttMaps bm = compute_board_att_maps(pos);
                    const Bitboard occ = pos.pieces();
                    const bool m_cheaper = (mode.rfind("threats_cheaper_exact", 0) == 0 || mode == "threats_edge_cheaper");
                    const bool m_ov      = (mode.rfind("threats_ov", 0) == 0);
                    const bool m_s1      = (mode.rfind("threats_s1", 0) == 0);
                    const bool m_d4nh    = (mode.rfind("threats_d4_nohang", 0) == 0);
                    const bool m_d4      = (!m_d4nh && (mode.rfind("threats_d4", 0) == 0 || mode == "threats_edge_d4"));
                    const bool m_enemy   = (mode == "threats_enemy_all");
                    const bool m_edge_all = (mode == "threats_edge_all");

                    auto should_omit = [&](Piece attkr, Square from, Square to, Piece attkd) -> bool {
                        if (m_edge_all) return true;
                        Color c1 = color_of(attkr), c2 = color_of(attkd);
                        if (c1 == c2) return false; // only enemy attacks!
                        if (m_enemy) return true;
                        PieceType pt1 = type_of(attkr), pt2 = type_of(attkd);
                        bool rev = (pt2 == PAWN) ? bool(Attacks::PseudoAttacks[c2][to] & from)
                                                 : bool(Attacks::attacks_bb(pt2, to, occ) & from);
                        bool ch_fwd = (PV[pt1] < PV[pt2]);
                        bool ch_rev = rev && (PV[pt2] < PV[pt1]);
                        if (m_cheaper) return ch_fwd || ch_rev;
                        bool ov_fwd = bool(bm.ov[c1] & to);
                        bool ov_rev = rev && bool(bm.ov[c2] & from);
                        if (m_ov) return ov_fwd || ov_rev;
                        bool hg_fwd = bool(bm.hang[c1] & to);
                        bool hg_rev = rev && bool(bm.hang[c2] & from);
                        if (m_s1) return ov_fwd || ov_rev || hg_fwd || hg_rev;
                        if (m_d4nh) return ch_fwd || ch_rev || ov_fwd || ov_rev;
                        if (m_d4) return ch_fwd || ch_rev || ov_fwd || ov_rev || hg_fwd || hg_rev;
                        return false;
                    };

                    std::array<std::array<i16, L1>, 2> acc_abl;
                    int32_t p_tot[2] = {0, 0};
                    for (Color p : {WHITE, BLACK}) {
                        acc_abl[p] = ft.biases;
                        const Square ksq = pos.square<KING>(p);
                        Bitboard bb = pos.pieces();
                        while (bb) {
                            Square sq = pop_lsb(bb);
                            IndexType idx = Features::HalfKAv2_hm::make_index(p, sq, pos.piece_on(sq), ksq);
                            const i16* w = &ft.weights[idx * L1];
                            for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                            p_tot[p] += ft.psqtWeights[idx * PSQTBuckets + bk];
                        }
                        if (is_edge) {
                            // FullThreats edge intervention: omit matching threat features from PSQT AND from L1 ONLY on edge_chan_mask!
                            Features::FullThreats::IndexList th_keep, th_omit;
                            auto rec = [&](Piece a, Square fr, Square to, Piece b) -> bool { return should_omit(a, fr, to, b); };
                            // Keep features not omitted:
                            append_filtered_full_threats(p, pos, th_keep, rec);
                            // Omitted features:
                            append_filtered_full_threats(p, pos, th_omit, [&](Piece a, Square fr, Square to, Piece b) { return !rec(a, fr, to, b); });
                            for (int t = 0; t < th_keep.ssize(); ++t) {
                                IndexType idx = th_keep[t];
                                const i8* w = &ft.threatAndPpWeights[idx * L1];
                                for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                                p_tot[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bk];
                            }
                            for (int t = 0; t < th_omit.ssize(); ++t) {
                                IndexType idx = th_omit[t];
                                const i8* w = &ft.threatAndPpWeights[idx * L1];
                                // Keep omitted threat weights on NON-masked L1 channels!
                                for (IndexType j = 0; j < L1; ++j)
                                    if (!edge_chan_mask[j]) acc_abl[p][j] += w[j];
                                // Omit from PSQT (for edge_all, omit only cheaper PSQT? No, omit matching threat PSQT!)
                            }
                        } else {
                            Features::FullThreats::IndexList th_list;
                            append_filtered_full_threats(p, pos, th_list, should_omit);
                            for (int t = 0; t < th_list.ssize(); ++t) {
                                IndexType idx = th_list[t];
                                const i8* w = &ft.threatAndPpWeights[idx * L1];
                                for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                                p_tot[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bk];
                            }
                        }
                        Features::PP_3Wide::IndexList pp_list;
                        Features::PP_3Wide::append_active_indices(p, pos, pp_list);
                        for (int t = 0; t < pp_list.ssize(); ++t) {
                            IndexType idx = pp_list[t];
                            const i8* w = &ft.threatAndPpWeights[idx * L1];
                            for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                            p_tot[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bk];
                        }
                    }
                    Color stm = pos.side_to_move();
                    ap = ((p_tot[stm] - p_tot[~stm]) / 2) / OutputScale;
                    av = propagate_from_acc(*net, bk, stm, acc_abl, mask1024.empty() ? nullptr : &mask1024);
                } else if (mode == "threats_cheaper" || mode == "threats_cheaper_l1") {
                    // Recompute accumulators omitting strictly cheaper-enemy FullThreats features (+ optional L1 mask!)
                    std::array<std::array<i16, L1>, 2> acc_abl;
                    int32_t p_tot[2] = {0, 0};
                    for (Color p : {WHITE, BLACK}) {
                        acc_abl[p] = ft.biases;
                        const Square ksq = pos.square<KING>(p);
                        Bitboard bb = pos.pieces();
                        while (bb) {
                            Square sq = pop_lsb(bb);
                            IndexType idx = Features::HalfKAv2_hm::make_index(p, sq, pos.piece_on(sq), ksq);
                            const i16* w = &ft.weights[idx * L1];
                            for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                            p_tot[p] += ft.psqtWeights[idx * PSQTBuckets + bk];
                        }
                        Features::FullThreats::IndexList th_list;
                        Features::FullThreats::append_active_indices(p, pos, th_list);
                        for (int t = 0; t < th_list.ssize(); ++t) {
                            IndexType idx = th_list[t];
                            if (is_cheaper_enemy_threat_idx(cheaper_lut, idx)) continue;
                            const i8* w = &ft.threatAndPpWeights[idx * L1];
                            for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                            p_tot[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bk];
                        }
                        Features::PP_3Wide::IndexList pp_list;
                        Features::PP_3Wide::append_active_indices(p, pos, pp_list);
                        for (int t = 0; t < pp_list.ssize(); ++t) {
                            IndexType idx = pp_list[t];
                            const i8* w = &ft.threatAndPpWeights[idx * L1];
                            for (IndexType j = 0; j < L1; ++j) acc_abl[p][j] += w[j];
                            p_tot[p] += ft.threatAndPpPsqtWeights[idx * PSQTBuckets + bk];
                        }
                    }
                    Color stm = pos.side_to_move();
                    ap = ((p_tot[stm] - p_tot[~stm]) / 2) / OutputScale;
                    av = propagate_from_acc(*net, bk, stm, acc_abl, mask1024.empty() ? nullptr : &mask1024);
                } else {
                    std::array<std::array<i16, L1>, 2> a_full, a_noth, a_nopp, a_onlyhk;
                    int32_t phk, pth, ppp;
                    compute_accumulators_split(net->featureTransformer, pos, bk,
                                               a_full, a_noth, a_nopp, a_onlyhk,
                                               phk, pth, ppp);
                    if (mode == "threats" || mode == "threats_all_l1") {
                        ap = phk + ppp;
                        av = propagate_from_acc(*net, bk, pos.side_to_move(), a_noth, mask1024.empty() ? nullptr : &mask1024);
                    } else if (mode == "pp3wide") {
                        ap = phk + pth;
                        av = propagate_from_acc(*net, bk, pos.side_to_move(), a_nopp);
                    }
                }
                out[i*6 + 0] = fp;
                out[i*6 + 1] = fv;
                out[i*6 + 2] = fp + fv;
                out[i*6 + 3] = ap;
                out[i*6 + 4] = av;
                out[i*6 + 5] = ap + av;
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int32_t));
    std::cerr << "Ablated " << N << " FENs (mode=" << mode << ", mask=" << mask1024.size()
              << ", seed=" << shuffle_seed << ") -> " << out_bin << "\n";
    return 0;
}

static int cmd_chan_deltas(const std::string& net_path, const std::string& fen_file,
                           const std::string& out_bin, uint64_t shuffle_seed, int nthreads) {
    auto net = load_sf19_network(net_path);
    if (shuffle_seed > 0) {
        shuffle_network(*net, shuffle_seed);
        std::cerr << "Applied shuffled-weight null seed=" << shuffle_seed << "\n";
    }
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    constexpr int HALF = L1 / 2; // 512 paired channels
    std::vector<int16_t> out(N * HALF, 0);
    nthreads = std::max(1, std::min(nthreads, 4));
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        auto accStack = std::make_unique<AccumulatorStack>();
        auto caches   = std::make_unique<AccumulatorCaches>(*net);
        alignas(CacheLineSize) TransformedFeatureType tf[FeatureTransformer::BufferSize];
        NNZInfo<L1> full_nnz;
        std::memset(full_nnz.bitset, 0xFF, sizeof(full_nnz.bitset));
        while (true) {
            size_t start = cursor.fetch_add(64);
            if (start >= N) break;
            size_t end = std::min(N, start + 64);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                if (pos.checkers()) continue;
                int32_t fp, fv, bk;
                eval_official_with_tf(*net, pos, *accStack, *caches, tf, fp, fv, bk);
                int16_t* row = &out[i * HALF];
                for (int c = 0; c < HALF; ++c) {
                    u8 a0 = tf[c], a1 = tf[c + HALF];
                    if (a0 == 0 && a1 == 0) { row[c] = 0; continue; }
                    tf[c] = 0; tf[c + HALF] = 0;
                    int32_t av = net->network[bk].propagate(tf, full_nnz) / OutputScale;
                    tf[c] = a0; tf[c + HALF] = a1;
                    int32_t d = fv - av;
                    row[c] = int16_t(std::clamp(d, -32000, 32000));
                }
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int16_t));
    std::cerr << "Computed 512-channel exact single-ablation deltas for " << N << " FENs -> " << out_bin << "\n";
    return 0;
}

static int cmd_edge_deltas(const std::string& net_path, const std::string& fen_file,
                           const std::string& out_bin, const std::string& pred_mode,
                           uint64_t shuffle_seed, int nthreads) {
    auto net = load_sf19_network(net_path);
    if (shuffle_seed > 0) shuffle_network(*net, shuffle_seed);
    auto fens = read_fens(fen_file);
    size_t N = fens.size();
    constexpr int HALF = L1 / 2;
    std::vector<int16_t> out(N * HALF, 0);
    nthreads = std::max(1, std::min(nthreads, 4));
    std::atomic<size_t> cursor{0};
    constexpr int PV[PIECE_TYPE_NB] = {0, 1, 3, 3, 5, 9, 100, 0};

    auto worker = [&]() {
        const auto& ft = net->featureTransformer;
        NNZInfo<L1> full_nnz;
        std::memset(full_nnz.bitset, 0xFF, sizeof(full_nnz.bitset));
        alignas(CacheLineSize) TransformedFeatureType tf_full[FeatureTransformer::BufferSize];
        alignas(CacheLineSize) TransformedFeatureType tf_abl[FeatureTransformer::BufferSize];
        alignas(CacheLineSize) TransformedFeatureType tf_work[FeatureTransformer::BufferSize];

        while (true) {
            size_t start = cursor.fetch_add(64);
            if (start >= N) break;
            size_t end = std::min(N, start + 64);
            for (size_t i = start; i < end; ++i) {
                Position pos;
                StateInfo st;
                pos.set(fens[i], false, &st);
                if (pos.checkers()) continue;
                int bk = (pos.count<ALL_PIECES>() - 1) / 4;
                const BoardAttMaps bm = compute_board_att_maps(pos);
                const Bitboard occ = pos.pieces();
                auto should_omit = [&](Piece attkr, Square from, Square to, Piece attkd) -> bool {
                    if (pred_mode == "all") return true;
                    Color c1 = color_of(attkr), c2 = color_of(attkd);
                    if (c1 == c2) return false;
                    PieceType pt1 = type_of(attkr), pt2 = type_of(attkd);
                    bool rev = (pt2 == PAWN) ? bool(Attacks::PseudoAttacks[c2][to] & from)
                                             : bool(Attacks::attacks_bb(pt2, to, occ) & from);
                    bool ch = (PV[pt1] < PV[pt2]) || (rev && PV[pt2] < PV[pt1]);
                    if (pred_mode == "cheaper") return ch;
                    bool ov = bool(bm.ov[c1] & to) || (rev && bool(bm.ov[c2] & from));
                    bool hg = bool(bm.hang[c1] & to) || (rev && bool(bm.hang[c2] & from));
                    return ch || ov || hg;
                };
                std::array<std::array<i16, L1>, 2> acc_f, acc_a;
                for (Color p : {WHITE, BLACK}) {
                    acc_f[p] = ft.biases;
                    const Square ksq = pos.square<KING>(p);
                    Bitboard bb = pos.pieces();
                    while (bb) {
                        Square sq = pop_lsb(bb);
                        IndexType idx = Features::HalfKAv2_hm::make_index(p, sq, pos.piece_on(sq), ksq);
                        const i16* w = &ft.weights[idx * L1];
                        for (IndexType j = 0; j < L1; ++j) acc_f[p][j] += w[j];
                    }
                    Features::PP_3Wide::IndexList pp_list;
                    Features::PP_3Wide::append_active_indices(p, pos, pp_list);
                    for (int t = 0; t < pp_list.ssize(); ++t) {
                        const i8* w = &ft.threatAndPpWeights[pp_list[t] * L1];
                        for (IndexType j = 0; j < L1; ++j) acc_f[p][j] += w[j];
                    }
                    acc_a[p] = acc_f[p];
                    Features::FullThreats::IndexList th_keep, th_omit;
                    append_filtered_full_threats(p, pos, th_keep, should_omit);
                    append_filtered_full_threats(p, pos, th_omit, [&](Piece a, Square fr, Square to, Piece b){ return !should_omit(a, fr, to, b); });
                    for (int t = 0; t < th_keep.ssize(); ++t) {
                        const i8* w = &ft.threatAndPpWeights[th_keep[t] * L1];
                        for (IndexType j = 0; j < L1; ++j) { acc_f[p][j] += w[j]; acc_a[p][j] += w[j]; }
                    }
                    for (int t = 0; t < th_omit.ssize(); ++t) {
                        const i8* w = &ft.threatAndPpWeights[th_omit[t] * L1];
                        for (IndexType j = 0; j < L1; ++j) acc_f[p][j] += w[j];
                    }
                }
                const Color stm = pos.side_to_move();
                const Color persp[2] = {stm, ~stm};
                NNZInfo<L1> tmp_nnz;
                for (IndexType p = 0; p < 2; ++p) {
                    FeatureTransformer::transform_perspective(acc_f[persp[p]], tf_full, p, tmp_nnz);
                    FeatureTransformer::transform_perspective(acc_a[persp[p]], tf_abl,  p, tmp_nnz);
                }
                std::memcpy(tf_work, tf_full, L1);
                int32_t fv = net->network[bk].propagate(tf_work, full_nnz) / OutputScale;
                int16_t* row = &out[i * HALF];
                for (int c = 0; c < HALF; ++c) {
                    if (tf_full[c] == tf_abl[c] && tf_full[c + HALF] == tf_abl[c + HALF]) { row[c] = 0; continue; }
                    tf_work[c] = tf_abl[c]; tf_work[c + HALF] = tf_abl[c + HALF];
                    int32_t av = net->network[bk].propagate(tf_work, full_nnz) / OutputScale;
                    tf_work[c] = tf_full[c]; tf_work[c + HALF] = tf_full[c + HALF];
                    row[c] = int16_t(std::clamp(fv - av, -32000, 32000));
                }
            }
        }
    };
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();
    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int16_t));
    std::cerr << "Computed 512-channel edge deltas (" << pred_mode << ", seed=" << shuffle_seed << ") for " << N << " FENs -> " << out_bin << "\n";
    return 0;
}

int main(int argc, char** argv) {
    Attacks::init();
    Position::init();
    if (argc < 4) {
        std::cerr << "Usage:\n"
                  << "  sf19_tool dump <net> <out_dir>\n"
                  << "  sf19_tool eval <net> <fen_file> <out_bin> [threads]\n"
                  << "  sf19_tool acts <net> <fen_file> <out_prefix> [threads]\n"
                  << "  sf19_tool ablate <net> <fen_file> <mask_file> <out_bin> <mode> [shuffle_seed] [threads]\n";
        return 1;
    }
    std::string cmd = argv[1];
    std::string net = argv[2];
    if (cmd == "dump") return cmd_dump(net, argv[3]);
    if (cmd == "eval") return cmd_eval(net, argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 4);
    if (cmd == "acts") return cmd_acts(net, argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 4);
    if (cmd == "ablate") {
        std::string mode = argc > 6 ? argv[6] : "paired";
        uint64_t seed = argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 0;
        int nt = argc > 8 ? std::atoi(argv[8]) : 4;
        return cmd_ablate(net, argv[3], argv[4], argv[5], mode, seed, nt);
    }
    if (cmd == "chan_deltas") {
        uint64_t seed = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 0;
        int nt = argc > 6 ? std::atoi(argv[6]) : 4;
        return cmd_chan_deltas(net, argv[3], argv[4], seed, nt);
    }
    if (cmd == "edge_deltas") {
        std::string pm = argc > 5 ? argv[5] : "d4";
        uint64_t seed = argc > 6 ? std::strtoull(argv[6], nullptr, 10) : 0;
        int nt = argc > 7 ? std::atoi(argv[7]) : 4;
        return cmd_edge_deltas(net, argv[3], argv[4], pm, seed, nt);
    }
    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
