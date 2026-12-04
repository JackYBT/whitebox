"""Joint offline benchmark combining train_tables (KPSQ/BASE/PAWN2D/QLESS/OPEN) with 230 zero-cost classical features (cfeats)."""
from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np

# We'll patch train_tables.cpp cleanly to load corpus_cfeats.bin as F15 (201 existing SF16 table entries) & F16 (24 AtkHarmony)!
HERE = Path(__file__).resolve().parent
src_p = HERE / "train_tables.cpp"
txt = src_p.read_text()

if "corpus_cfeats.bin" not in txt:
    txt = txt.replace(
        "    int16_t terms[32];  // SF16 subterms [0..31] from corpus_sf16.bin",
        "    int16_t terms[32];  // SF16 subterms [0..31] from corpus_sf16.bin\n    int16_t cfeats[230]; // 230 exact SF16 classical table & harmony counts",
        1,
    )
    txt = txt.replace(
        "    int off[15];\n    int sz[15];",
        "    int off[17];\n    int sz[17];",
        1,
    )
    txt = txt.replace(
        "        const int sizes[15] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16};\n        total_scores = 0;\n        for (int i = 0; i < 15; ++i) {",
        "        const int sizes[17] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24};\n        total_scores = 0;\n        for (int i = 0; i < 17; ++i) {",
        1,
    )
    txt = txt.replace(
        "    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)",
        """    // F15 EXISTING_TABLES (206 Scores: Mobility Q/noQ 132 + PieceBonuses 20 + Passed 12 + Threats 22 + PawnStruct 20, 0% NPS!)
    if (M & (1u << 15)) {
        for (int k = 0; k < 206; ++k) {
            if (smp.cfeats[k] != 0) add_f(fv, L.off[15] + k, float(smp.cfeats[k]));
        }
    }
    // F16 ATK_HARMONY (24 Scores: Undef/PawnDef/Pinned/CenterAtk/EnemyHalfAtk/KingRingAtk x N,B,R,Q)
    if (M & (1u << 16)) {
        for (int k = 0; k < 24; ++k) {
            if (smp.cfeats[206 + k] != 0) add_f(fv, L.off[16] + k, float(smp.cfeats[206 + k]));
        }
    }

    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)""",
        1,
    )
    txt = txt.replace(
        '    std::ifstream fd9("analysis/corpus_d9.bin", std::ios::binary);',
        '    std::ifstream fd9("analysis/corpus_d9.bin", std::ios::binary);\n    std::ifstream fcf("analysis/corpus_cfeats.bin", std::ios::binary);',
        1,
    )
    txt = txt.replace(
        "    std::vector<int32_t> s16(N * 56), s19(N * 16), d9(N * 6);\n    f16.read(reinterpret_cast<char*>(s16.data()), s16.size() * sizeof(int32_t));\n    f19.read(reinterpret_cast<char*>(s19.data()), s19.size() * sizeof(int32_t));\n    fd9.read(reinterpret_cast<char*>(d9.data()), d9.size() * sizeof(int32_t));",
        "    std::vector<int32_t> s16(N * 56), s19(N * 16), d9(N * 6);\n    std::vector<int16_t> cf(N * 230, 0);\n    f16.read(reinterpret_cast<char*>(s16.data()), s16.size() * sizeof(int32_t));\n    f19.read(reinterpret_cast<char*>(s19.data()), s19.size() * sizeof(int32_t));\n    fd9.read(reinterpret_cast<char*>(d9.data()), d9.size() * sizeof(int32_t));\n    if (fcf) fcf.read(reinterpret_cast<char*>(cf.data()), cf.size() * sizeof(int16_t));",
        1,
    )
    txt = txt.replace(
        "        for (int t = 0; t < 32; ++t) s.terms[t] = (int16_t)std::clamp<int32_t>(r16[t], -30000, 30000);",
        "        for (int t = 0; t < 32; ++t) s.terms[t] = (int16_t)std::clamp<int32_t>(r16[t], -30000, 30000);\n        std::memcpy(s.cfeats, &cf[i * 230], 230 * sizeof(int16_t));",
        1,
    )
    txt = txt.replace("for (int fam = 0; fam < 15; ++fam)", "for (int fam = 0; fam < 17; ++fam)", 1)
    src_p.write_text(txt)
    print("Patched train_tables.cpp with F15 (EXISTING_TABLES) and F16 (ATK_HARMONY)!")
else:
    print("Already patched.")
