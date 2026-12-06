# WhiteBox 2 evidence

- `SPRT-vs-SF16.txt`: fishtest-style SPRTs and the fixed 1,000-game VLTC run against untouched Stockfish 16 classical (verbatim result block).
- `FIELD.md`: two six-engine classical field runs, including direct margins against Stockfish 11.
- `../games/queen-sacrifice.pgn`: the featured game, verbatim from the STC SPRT run (batch 912, game 18).

SPRT method: fishtest's pinned statistics (commit d7567bda) and pinned fastchess, colour-reversed pairs, UHO_Lichess_4852_v1 book, draw adjudication (move 34 / 8 moves / 20 cp), no resign adjudication. Clocks were scaled to fishtest's 672,000 nps reference and frozen before the first game; nominal 10+0.1, 60+0.6 and 180+1.8 ran as 3.909+0.039, 24.562+0.246 and 71.391+0.714 on the test machines. Confidence intervals after a sequential stop are descriptive. These are independent runs, not official fishtest submissions. Disclosed differences from fishtest workers: non-PGO SSE4.1 builds, STC and LTC run concurrently, one speed calibration per resource class. An independent replay of all 4,810 SPRT/VLTC games found 662,599 legal plies, exact colour-reversed pairs and W/D/L matching the runner.
