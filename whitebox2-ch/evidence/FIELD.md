# WhiteBox 2-CH against the six-engine classical field

One run, the same run as "run 2" in [`../../whitebox2/evidence/FIELD.md`](../../whitebox2/evidence/FIELD.md). Stockfish 16 classical, WhiteBox 2 and WhiteBox 2-CH each played every opponent on the same colour-reversed UHO_Lichess_4852_v1 openings: 500 pairs per cell at 10+0.1 (1,000 games) and 100 pairs at 60+0.6 (200 games). Clocks are actual wall time, not scaled; one thread; Hash 16 MiB at 10+0.1, 64 MiB at 60+0.6; `Use NNUE=false` wherever supported; no tablebases, own books or resign adjudication. Draw adjudication after move 34 when both engines stay within 20 cp for eight moves. Clang -O3, SSE4.1/POPCNT, no PGO/LTO; four games at a time in four-core cloud containers (CPU model not exposed).

Opponents: Stockfish 11, Stockfish 12 with NNUE off, Berserk 4.7 HCE, Ethereal 12.50, Xiphos 0.6, Weiss 2.0. Opponent-vs-opponent games were not played. Ratings come from one Bradley-Terry fit per clock with the field mean at zero; brackets are 95% intervals (pentanomial per cell; 5,000-resample common-opening bootstrap for gains). These are relative ratings for this test, not CCRL or human ratings.

## Gain over Stockfish 16 classical through the field

| Clock | WhiteBox 2-CH | WhiteBox 2 (same run) | WhiteBox 2-CH minus WhiteBox 2 |
|---|---:|---:|---:|
| 10+0.1 | +52.2 [+42.6, +61.6] | +55.3 [+46.4, +64.4] | -3.2 [-12.2, +5.5] |
| 60+0.6 | +65.7 [+49.0, +82.8] | +46.8 [+26.6, +65.2] | +18.8 [0.0, +37.9] |

The field does not separate WhiteBox 2-CH from WhiteBox 2 at either clock. At 60+0.6 the point estimate favours WhiteBox 2-CH, but its interval reaches zero, and the equal-weight mean of the six opponent margins gives +16.6 [-3.5, +36.7]. At 10+0.1 the two are level. The field gains are smaller than the direct margins against Stockfish 16 (+86.4 and +90.2 in the SPRTs): head-to-head margins against a parent overstate general strength.

## WhiteBox 2-CH against each opponent

| Opponent | 10+0.1 W / D / L | 10+0.1 Elo | 60+0.6 W / D / L | 60+0.6 Elo |
|---|---:|---:|---:|---:|
| Stockfish 11 | 454 / 397 / 149 | +109.5 [+96.2, +122.7] | 92 / 83 / 25 | +121.1 [+96.7, +145.4] |
| Stockfish 12 NNUE off | 453 / 394 / 153 | +107.5 [+93.4, +121.6] | 95 / 85 / 20 | +137.0 [+109.8, +164.1] |
| Berserk 4.7 HCE | 497 / 377 / 126 | +135.4 [+121.9, +148.8] | 91 / 92 / 17 | +134.9 [+110.2, +159.7] |
| Ethereal 12.50 | 718 / 258 / 24 | +297.3 [+279.5, +315.1] | 140 / 57 / 3 | +291.3 [+255.1, +327.5] |
| Xiphos 0.6 | 723 / 253 / 24 | +300.6 [+282.6, +318.7] | 137 / 62 / 1 | +288.0 [+254.9, +321.2] |
| Weiss 2.0 | 812 / 176 / 12 | +381.7 [+358.4, +405.0] | 154 / 45 / 1 | +350.2 [+307.0, +393.4] |

## Limits

Six source-available classical engines; closed engines (for example Komodo, Houdini) and neural engines were not tested. Different engines use different centipawn scales, which affects the shared draw-adjudication rule. The run recorded 4 time forfeits at 10+0.1 (all in one WhiteBox 2-CH vs Stockfish 11 batch, two losses for each side) and 3 at 60+0.6 (one WhiteBox 2 vs Stockfish 11 batch); all were retained. Provider preemptions were repaired by filling only missing colour seats; no completed game was replayed or discarded. The PGNs of this run are not included in this repository.
