"""Upgrade train_tables.cpp with F17 (MAT_QUAD_ONLY 36 Scores), smart selective zero-mean (zm=2), and optional corpus_prefix."""
from __future__ import annotations

from pathlib import Path

p = Path(__file__).resolve().parent / "train_tables.cpp"
txt = p.read_text()

if "MAT_QUAD_ONLY" not in txt:
    txt = txt.replace(
        "    int off[17];\n    int sz[17];",
        "    int off[18];\n    int sz[18];",
        1,
    )
    txt = txt.replace(
        "        const int sizes[17] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24};\n        total_scores = 0;\n        for (int i = 0; i < 17; ++i) {",
        "        const int sizes[18] = {208, 608, 1824, 2432, 3648, 250, 390, 147, 208, 208, 41, 152, 128, 64, 16, 206, 24, 36};\n        total_scores = 0;\n        for (int i = 0; i < 18; ++i) {",
        1,
    )
    txt = txt.replace(
        "    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)",
        """    // F17 MAT_QUAD_ONLY (36 Scores: 21 QuadraticOurs + 15 QuadraticTheirs ONLY, zero linear piece-value shift!)
    if (M & (1u << 17)) {
        int pc[2][6];
        for (int c = 0; c < 2; ++c) {
            pc[c][0] = popcount64(b.bb[c][2]) > 1 ? 1 : 0;
            pc[c][1] = popcount64(b.bb[c][0]);
            pc[c][2] = popcount64(b.bb[c][1]);
            pc[c][3] = popcount64(b.bb[c][2]);
            pc[c][4] = popcount64(b.bb[c][3]);
            pc[c][5] = popcount64(b.bb[c][4]);
        }
        int qi = 0;
        for (int pt1 = 0; pt1 <= 5; ++pt1)
            for (int pt2 = 0; pt2 <= pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[0][pt2] - pc[1][pt1] * pc[1][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[17] + qi, d);
                qi++;
            }
        for (int pt1 = 1; pt1 <= 5; ++pt1)
            for (int pt2 = 0; pt2 < pt1; ++pt2) {
                float d = float(pc[0][pt1] * pc[1][pt2] - pc[1][pt1] * pc[0][pt2]) / 16.0f;
                if (d != 0.0f) add_f(fv, L.off[17] + qi, d);
                qi++;
            }
    }

    // F14 TERM_CAL (16 Scores: linear rescaling of SF16's 16 existing subterms, divided by 100)""",
        1,
    )
    txt = txt.replace(
        '    int zero_mean = (argc > 7) ? std::atoi(argv[7]) : 0;',
        '    int zero_mean = (argc > 7) ? std::atoi(argv[7]) : 0;\n    std::string prefix = (argc > 8) ? argv[8] : "analysis/corpus";',
        1,
    )
    txt = txt.replace(
        '    std::ifstream ff("analysis/corpus.fens");\n    std::ifstream mf("analysis/corpus_meta.tsv");\n    std::ifstream f16("analysis/corpus_sf16.bin", std::ios::binary);\n    std::ifstream f19("analysis/corpus_sf19.bin", std::ios::binary);\n    std::ifstream fd9("analysis/corpus_d9.bin", std::ios::binary);\n    std::ifstream fcf("analysis/corpus_cfeats.bin", std::ios::binary);',
        '    std::ifstream ff(prefix + ".fens");\n    std::ifstream mf(prefix + "_meta.tsv");\n    std::ifstream f16(prefix + "_sf16.bin", std::ios::binary);\n    std::ifstream f19(prefix + "_sf19.bin", std::ios::binary);\n    std::ifstream fd9(prefix + "_d9.bin", std::ios::binary);\n    std::ifstream fcf(prefix + "_cfeats.bin", std::ios::binary);',
        1,
    )
    txt = txt.replace("for (int fam = 0; fam < 17; ++fam)", "for (int fam = 0; fam < 18; ++fam)", 1)
    # Enhance zero_mean: zm==1 zeros PSQT+KPSQ; zm==2 zeros ONLY BASE/QLESS/OPEN PSQT + MobilityBonus (preserving KPSQ zone interaction!)
    old_zm = """        const int zcnts[4] = {1, 3, 4, 6};
        for (int fi = 0; fi < 4; ++fi) {"""
    new_zm = """        if (L.off[15] >= 0) {
            // Zero-mean MobilityBonus per piece type in Q>0 and Q==0 so it never shifts raw piece values!
            const int moff[4] = {0, 9, 23, 38};
            const int mlen[4] = {9, 14, 15, 28};
            for (int q = 0; q < 2; ++q)
                for (int pt = 0; pt < 4; ++pt)
                    zm(L.off[15] + q * 66 + moff[pt], mlen[pt]);
        }
        const int zcnts[4] = {1, 3, 4, 6};
        if (zero_mean == 1)
        for (int fi = 0; fi < 4; ++fi) {"""
    assert old_zm in txt
    txt = txt.replace(old_zm, new_zm, 1)
    p.write_text(txt)
    print("Patched train_tables.cpp cleanly for Wave 2!")
else:
    print("Already patched.")
