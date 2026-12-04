"""Add Wave 3 feature families (F18 COORD_MATRIX, F19 KD_EXTRA, F20 KPSQ_3Z_QSPLIT, F21 PSQT_4PHASE) to train_tables.cpp."""
from __future__ import annotations

from pathlib import Path

p = Path(__file__).resolve().parent / "train_tables.cpp"
txt = p.read_text()

if "COORD_MATRIX" not in txt:
    txt = txt.replace(
        "    int16_t cfeats[230]; // 230 exact SF16 classical table & harmony counts",
        "    int16_t cfeats[230]; // 230 exact SF16 classical table & harmony counts\n    int16_t w3c[128];    // 128 Wave 3 coord/attack/king-danger counts\n    uint8_t q_side[2];   // 1 if side c has >=1 queen\n    uint8_t n_pcs;       // total pieces on board (2..32)",
        1,
    )
    txt = txt.replace(
        "    int off[18];\n    int sz[18];",
        "    int off[22];\n    int sz[22];",
        1,
    )
    txt = txt.replace(
        "        const int sizes[18] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24, 36};\n        total_scores = 0;\n        for (int i = 0; i < 18; ++i) {",
        "        const int sizes[22] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24, 36, 100, 20, 3648, 832};\n        total_scores = 0;\n        for (int i = 0; i < 22; ++i) {",
        1,
    )
    # Add F20 (KPSQ_3Z_QSPLIT) and F21 (PSQT_4PHASE) inside piece loop
    txt = txt.replace(
        "                if ((M & (1u << 9)) && open_w > 0.0f) { // F9 OPEN_PSQT\n                    int sl = base_psqt_slot(pt, rs);\n                    if (sl >= 0) add_f(fv, L.off[9] + sl, sgn * open_w);\n                }",
        """                if ((M & (1u << 9)) && open_w > 0.0f) { // F9 OPEN_PSQT
                    int sl = base_psqt_slot(pt, rs);
                    if (sl >= 0) add_f(fv, L.off[9] + sl, sgn * open_w);
                }
                if (M & (1u << 21)) { // F21 PSQT_4PHASE (4 piece-count buckets: 0..8, 9..16, 17..24, 25..32)
                    int sl = base_psqt_slot(pt, rs);
                    int pb = std::min((int(smp.n_pcs) - 1) / 8, 3);
                    if (sl >= 0) add_f(fv, L.off[21] + pb * 208 + sl, sgn);
                }""",
        1,
    )
    txt = txt.replace(
        "                    if (M & (1u << 4)) { // F4 KPSQ_6Z\n                        int sl1 = kpsq_slot(0, pt, sq_own);\n                        int sl2 = kpsq_slot(1, pt, sq_opp);\n                        if (sl1 >= 0) add_f(fv, L.off[4] + kz6[c] * 608 + sl1, sgn);\n                        if (sl2 >= 0) add_f(fv, L.off[4] + kz6[opp] * 608 + sl2, -sgn);\n                    }",
        """                    if (M & (1u << 4)) { // F4 KPSQ_6Z
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[4] + kz6[c] * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[4] + kz6[opp] * 608 + sl2, -sgn);
                    }
                    if (M & (1u << 20)) { // F20 KPSQ_3Z_QSPLIT (3 king zones x 2 opp_has_queen states!)
                        int z_c   = kz3[c]   * 2 + smp.q_side[opp];
                        int z_opp = kz3[opp] * 2 + smp.q_side[c];
                        int sl1 = kpsq_slot(0, pt, sq_own);
                        int sl2 = kpsq_slot(1, pt, sq_opp);
                        if (sl1 >= 0) add_f(fv, L.off[20] + z_c * 608 + sl1, sgn);
                        if (sl2 >= 0) add_f(fv, L.off[20] + z_opp * 608 + sl2, -sgn);
                    }""",
        1,
    )
    txt = txt.replace(
        "    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)",
        """    // F18 COORD_MATRIX (100 Scores: DefendedBy 30 + AttackedBy_NoPDef 30 + AttackedBy_PDef 30 + Overload 5 + DblDef 5)
    if (M & (1u << 18)) {
        for (int k = 0; k < 100; ++k)
            if (smp.w3c[k] != 0) add_f(fv, L.off[18] + k, float(smp.w3c[k]));
    }
    // F19 KD_EXTRA (20 Scores: KingDanger 8 + SafeMob 4 + OppCastle/RookPasser/Blockade/Batteries 8)
    if (M & (1u << 19)) {
        for (int k = 0; k < 20; ++k)
            if (smp.w3c[100 + k] != 0) add_f(fv, L.off[19] + k, float(smp.w3c[100 + k]));
    }

    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)""",
        1,
    )
    txt = txt.replace(
        '    std::ifstream fcf(prefix + "_cfeats.bin", std::ios::binary);',
        '    std::ifstream fcf(prefix + "_cfeats.bin", std::ios::binary);\n    std::ifstream fw3(prefix + "_w3coord.bin", std::ios::binary);',
        1,
    )
    txt = txt.replace(
        "    std::vector<int16_t> cf(N * 230, 0);",
        "    std::vector<int16_t> cf(N * 230, 0);\n    std::vector<int16_t> w3(N * 128, 0);",
        1,
    )
    txt = txt.replace(
        "    if (fcf) fcf.read(reinterpret_cast<char*>(cf.data()), cf.size() * sizeof(int16_t));",
        "    if (fcf) fcf.read(reinterpret_cast<char*>(cf.data()), cf.size() * sizeof(int16_t));\n    if (fw3) fw3.read(reinterpret_cast<char*>(w3.data()), w3.size() * sizeof(int16_t));",
        1,
    )
    txt = txt.replace(
        "        std::memcpy(s.cfeats, &cf[i * 230], 230 * sizeof(int16_t));",
        "        std::memcpy(s.cfeats, &cf[i * 230], 230 * sizeof(int16_t));\n        std::memcpy(s.w3c, &w3[i * 128], 128 * sizeof(int16_t));\n        s.q_side[0] = (s.board.bb[0][4] != 0) ? 1 : 0;\n        s.q_side[1] = (s.board.bb[1][4] != 0) ? 1 : 0;\n        s.n_pcs = (uint8_t)std::clamp<int32_t>(r16[46], 2, 32);",
        1,
    )
    txt = txt.replace("for (int fam = 0; fam < 18; ++fam)", "for (int fam = 0; fam < 22; ++fam)", 1)
    # Zero-mean PSQT_4PHASE per piece type per bucket in zm==2
    txt = txt.replace(
        "        for (int fam : {0, 8, 9}) {",
        "        if (L.off[21] >= 0) {\n            for (int pb = 0; pb < 4; ++pb) {\n                zm(L.off[21] + pb * 208, 48);\n                for (int pt = 0; pt < 5; ++pt) zm(L.off[21] + pb * 208 + 48 + pt * 32, 32);\n            }\n        }\n        for (int fam : {0, 8, 9}) {",
        1,
    )
    p.write_text(txt)
    print("Patched train_tables.cpp with F18, F19, F20, F21!")
else:
    print("Already patched.")
