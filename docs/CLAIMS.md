# Historical results

The headline build is `WhiteBox` (historical candidate `w5_dl01s80`). It applies T3254 and its mechanistic patch to Stockfish 16 classical. NNUE is off, Threads=1, Hash=16 MiB. Elo is relative to the named opponent; intervals use colour-paired outcomes.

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
