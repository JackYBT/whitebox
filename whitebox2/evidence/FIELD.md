# WhiteBox 2 against a six-engine classical field

Two independent runs. Every target (Stockfish 16 classical, WhiteBox 2, and in run 1 WhiteBox v1) played every opponent on the same colour-reversed UHO_Lichess_4852_v1 openings. Clocks are actual wall time; one thread; Hash 16 MiB at 10+0.1, 64 MiB at 60+0.6; `Use NNUE=false` wherever supported; no tablebases, books or resign adjudication. Draw adjudication after move 34 when both engines stay within 20 cp for eight moves. Clang -O3, SSE4.1/POPCNT, no PGO/LTO. Elo is logistic; brackets are 95% intervals (pentanomial per cell; opening-bootstrap for field gains).

Opponents: Stockfish 11, Stockfish 12 with NNUE off, Berserk 4.7 HCE, Ethereal 12.50, Xiphos 0.6, Weiss 2.0. Opponent-vs-opponent games were not played. These are relative ratings for this test, not CCRL or human ratings.

## Gain over Stockfish 16 classical through the field

The field gain is smaller than the head-to-head margin. That is the honest number for "how much stronger in general"; the head-to-head SPRT is the number for "how much stronger than its parent".

| Clock | Run | Field gain over SF16 | Direct match vs SF16 (same run) |
|---|---|---:|---:|
| 10+0.1 | 1 (1,000 games/cell) | +54.0 [+44.5, +62.9] | +73.5 [+63.9, +83.4] |
| 10+0.1 | 2 (1,000 games/cell) | +55.3 [+46.4, +64.4] | not played |
| 60+0.6 | 1 (200 games/cell) | +22.8 [+5.4, +40.5] | +60.2 [+44.8, +76.5] |
| 60+0.6 | 2 (200 games/cell) | +46.8 [+26.6, +65.2] | not played |

At 60+0.6 the two runs differ (+22.8 vs +46.8); both intervals exclude zero, but the size of the long-clock field gain is uncertain. In run 1 the equal-weight mean of opponent margins at 60+0.6 was +15.5 [-3.6, +34.4], which does not exclude zero.

## WhiteBox 2 margin against each opponent

| Opponent | 10+0.1 run 1 | 10+0.1 run 2 | 60+0.6 run 1 | 60+0.6 run 2 |
|---|---:|---:|---:|---:|
| Stockfish 11 | +107.9 [+93.0, +122.8] | +107.5 [+93.4, +121.6] | +81.4 [+54.7, +108.0] | +103.7 [+77.3, +130.2] |
| Stockfish 12 NNUE off | +101.5 [+87.5, +115.5] | +97.7 [+83.8, +111.6] | +103.7 [+76.2, +131.2] | +113.3 [+89.5, +137.0] |
| Berserk 4.7 HCE | +130.9 [+117.1, +144.7] | +143.5 [+129.2, +157.8] | +99.9 [+74.7, +125.2] | +103.7 [+80.1, +127.4] |
| Ethereal 12.50 | +318.2 [+298.6, +337.9] | +308.2 [+289.4, +327.1] | +246.3 [+213.9, +278.6] | +260.5 [+220.7, +300.3] |
| Xiphos 0.6 | +310.3 [+291.4, +329.3] | +319.7 [+300.6, +338.9] | +288.1 [+251.3, +324.8] | +311.7 [+275.5, +348.0] |
| Weiss 2.0 | +394.6 [+370.5, +418.8] | +386.6 [+362.7, +410.5] | +322.7 [+277.8, +367.5] | +330.2 [+289.2, +371.2] |

For reference, Stockfish 16 classical scored +59.6 [+46.7, +72.5] (run 1) and +47.9 [+34.9, +60.9] (run 2) against Stockfish 11 at 10+0.1.

## Limits

Six source-available classical engines; closed engines (for example Komodo, Houdini) and neural engines were not tested, so no "strongest classical engine" claim follows beyond this field. Different engines use different centipawn scales, which affects the shared draw-adjudication rule. Hardware was cloud CPUs with four-core affinity; CPU model not exposed. Run 2 recorded 4 time forfeits at 10+0.1 and 3 at 60+0.6, all retained. Provider preemptions were repaired by filling only missing colour seats; no completed game was replayed or discarded.
