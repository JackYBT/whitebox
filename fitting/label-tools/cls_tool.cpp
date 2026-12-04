// cls_tool.cpp — Fast exact Classical (referee 6a8767a) + claude-bignet-1 Tempo batch evaluator.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

extern "C" int referee_classical(const char* fen);

static int claude_tempo_from_fen(const std::string& fen) {
    int units = 0;
    for (char ch : fen) {
        if (ch == ' ') break;
        switch (ch) {
            case 'N': case 'n': case 'B': case 'b': units += 1; break;
            case 'R': case 'r': units += 2; break;
            case 'Q': case 'q': units += 4; break;
            default: break;
        }
    }
    double mg = std::min(units, 24) / 24.0;
    return int(std::lround(101.0 * mg + 5.0 * (1.0 - mg)));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: cls_tool <fen_file> <out_bin> [threads=4]\n";
        return 1;
    }
    std::ifstream ifs(argv[1]);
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

    // Warm up static init before spawning threads
    (void) referee_classical("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

    size_t N = fens.size();
    std::vector<int32_t> out(N * 3, 0); // cls_eval, tempo, cls_plus_tempo
    int nthreads = argc > 3 ? std::max(1, std::min(std::atoi(argv[3]), 4)) : 4;
    std::atomic<size_t> cursor{0};

    auto worker = [&]() {
        while (true) {
            size_t start = cursor.fetch_add(256);
            if (start >= N) break;
            size_t end = std::min(N, start + 256);
            for (size_t i = start; i < end; ++i) {
                int c = referee_classical(fens[i].c_str());
                int t = claude_tempo_from_fen(fens[i]);
                out[i * 3 + 0] = c;
                out[i * 3 + 1] = t;
                out[i * 3 + 2] = c + t;
            }
        }
    };

    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    std::ofstream ofs(argv[2], std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(int32_t));
    std::cerr << "Classical evaluated " << N << " FENs -> " << argv[2] << "\n";
    return 0;
}
