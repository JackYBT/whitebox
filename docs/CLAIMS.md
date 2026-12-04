# Historical results

## Compact WhiteBox v1

The source is the frozen W4_10_CW_PH6_ZMOB model: 6,902 stored fitted integers, no king-zone-specific fitted piece-square blocks. All four pre-registered counts completed with one score look per leg. NNUE was disabled, Threads=1, Hash=16 MiB; no adjudication. There were zero aborted games and zero time losses.

| Opponent and clock | Games | W / D / L | Elo [95% interval] |
|---|---:|---:|---:|
| T3254, 10+0.1 | 8,000 | 2185 / 4463 / 1352 | +36.31 [31.84, 40.79] |
| T3254, 60+0.6 | 1,000 | 208 / 658 / 134 | +25.76 [14.71, 36.86] |
| Stockfish 16 classical, 10+0.1 | 4,000 | 1107 / 2242 / 651 | +39.78 [33.41, 46.18] |
| Stockfish 16 classical, 60+0.6 | 1,000 | 219 / 652 / 129 | +31.35 [20.43, 42.34] |

The release replayed all 14,000 games and 2,069,335 legal plies, matching the recorded results and clocks. The four opening sets are mutually disjoint by board placement. An additional release check found zero overlaps with all 631,948 earlier game starts, 34 source books and three training corpora included in this release. That bounded check supplements the study's original plaintext sibling scan; it does not claim access to every external archive.

Historical Linux SHA-256: `0a95458cd0db` prefix for the compact player, `dfe0fd2c9312` for T3254 and `4ab32d73a2e0` for Stockfish 16 classical. Exact hashes per leg are in the audited JSON. Measured speed ratios were 0.921 [0.901, 0.940] against T3254 and 0.964 [0.946, 0.983] against Stockfish 16 classical. Compact v1's bench is exactly 2,098,283 nodes at depth 13 on both recorded original platforms and the release check.

The corresponding data are `evidence/compact/games/C1` through `C4`, explicit opening books, `COMPACT-CLAIMS.json`, `nps.json` and `linux_shas.json`. A later optimized model would require its own identification and evidence; these results identify v1.

## Secondary interpretability-guided NetZones

The following completed claims describe the secondary `WhiteBox-NetZones` build (historical candidate `w5_dl01s80`). These results are separate from the compact model above. It applies T3254 and its mechanistic patch to Stockfish 16 classical. NNUE is off, Threads=1, Hash=16 MiB. Elo is relative to the named opponent; intervals use colour-paired outcomes.

| Experiment | Games | W / D / L | Elo [95% interval] |
|---|---:|---:|---:|
| T3254, 10+0.1 confirmation | 8,000 | 2052 / 4814 / 1134 | +40.04 [35.83, 44.27] |
| T3254, 60+0.6 confirmation | 1,000 | 200 / 685 / 115 | +29.60 [19.43, 39.83] |
| Stockfish 16 classical, 10+0.1 | 4,000 | 1137 / 2347 / 516 | +54.38 [48.44, 60.35] |
| Stockfish 16 classical, 60+0.6 | 592 | 110 / 429 / 53 | +33.56 [21.28, 45.91] |
| Attribution: net zones vs T3254 | 4,000 | 1034 / 2385 / 581 | +39.52 [33.60, 45.46] |
| Attribution: geometric 16 zones vs T3254 | 4,000 | 1050 / 2332 / 618 | +37.67 [31.83, 43.53] |
| Attribution: earlier 12 zones vs T3254 | 4,000 | 1018 / 2397 / 585 | +37.76 [31.83, 43.71] |
| Attribution: net vs geometric zones | 3,952 | 681 / 2653 / 618 | +5.54 [0.42, 10.66] |

The last two incomplete scheduled endpoints (592 of 1,000 direct long games and 3,952 of 4,000 attribution games) are reported at their actual counts and are not presented as completed fixed-count confirmations. The original 8,000 + 1,000 T3254 confirmations completed. No time forfeits were removed.

`evidence/mechanistic/games/` retains PGNs and result JSONL files for all these experiments, development screens and the unsuccessful F add-on. `evidence/mechanistic/reported-results.json` preserves the study summaries. Recompute and independently replay the claimed games with:

```sh
python3 tools/audit_results.py --replay
```

`evidence/CLAIMS.json` records hashes, clocks, outcomes and replay totals for the audited claims. Earlier F/w10 claims and complete evidence live in the optional `later/` directory. A short reproduction replay checks plumbing and legal play; it is not a new strength result.
