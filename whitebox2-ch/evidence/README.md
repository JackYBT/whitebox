# WhiteBox 2-CH evidence

- `SPRT.txt`: fishtest-style SPRTs against untouched Stockfish 16 classical and against WhiteBox 2 (result blocks).
- `pgn/`: every game of those four SPRTs, 19,048 games, one gzipped PGN per test (verbatim fastchess output, batches in opening order).
- `FIELD.md`: the six-engine classical field run (the same run as WhiteBox 2's run 2).
- `summary.json`: machine-readable W/D/L, pentanomial counts, Elo, LLR, game endings, PGN hashes and tested binary hashes.
- `../CH-on-WhiteBox2.diff`: what correction history adds on top of WhiteBox 2 (documentation; `build.sh` uses the full patch against Stockfish 16).

## Results at a glance

| WhiteBox 2-CH vs | Clock | Games | W / D / L | Elo, 95% interval | Result |
|---|---|---:|---:|---:|---|
| Stockfish 16 classical | 10+0.1, SPRT [0, 2] | 1,600 | 704 / 582 / 314 | +86.4 ± 11.4 | passed, LLR 2.93 |
| Stockfish 16 classical | 60+0.6, SPRT [0.5, 2.5] | 1,476 | 603 / 645 / 228 | +90.2 ± 10.5 | passed, LLR 2.94 |
| WhiteBox 2 | 10+0.1, SPRT [0, 2] | 12,000 | 3,456 / 5,206 / 3,338 | +3.4 ± 3.7 | inconclusive at the 12,000-game cap, LLR 0.94 |
| WhiteBox 2 | 60+0.6, SPRT [0.5, 2.5] | 3,972 | 1,189 / 1,886 / 897 | +25.6 ± 6.0 | passed, LLR 2.94 (continued past a 3,000-game cap; see `SPRT.txt`) |

## Fixed-game matches (same study, not SPRTs)

Before the SPRTs' outcomes were known, the same study registered fixed-length matches to measure how WhiteBox 2's evaluation and correction history combine. The five matches at each clock played the same openings. Elo is for the first-named engine, with a 95% pentanomial interval. The PGNs of these matches are not included in this repository (about 120 MB uncompressed).

| Match | 10+0.1 games | 10+0.1 W / D / L | 10+0.1 Elo | 60+0.6 games | 60+0.6 W / D / L | 60+0.6 Elo |
|---|---:|---:|---:|---:|---:|---:|
| WhiteBox 2-CH vs Stockfish 16 classical | 4,000 | 1,723 / 1,530 / 747 | +86.5 ± 7.3 | 2,016 | 828 / 864 / 324 | +88.7 ± 8.8 |
| Stockfish 16 + correction history vs Stockfish 16 classical | 4,000 | 1,287 / 1,821 / 892 | +34.4 ± 6.7 | 2,016 | 627 / 1,020 / 369 | +44.7 ± 8.1 |
| WhiteBox 2-CH vs Stockfish 16 + correction history | 4,000 | 1,418 / 1,627 / 955 | +40.4 ± 6.9 | 3,024 | 1,025 / 1,403 / 596 | +49.6 ± 6.6 |
| WhiteBox 2-CH vs WhiteBox 2 | 4,000 | 1,159 / 1,710 / 1,131 | +2.4 ± 6.4 | 3,024 | 884 / 1,480 / 660 | +25.8 ± 6.6 |
| WhiteBox 2 vs Stockfish 16 classical (control) | 4,000 | 1,642 / 1,573 / 785 | +75.6 ± 7.1 | 2,016 | 783 / 876 / 357 | +74.5 ± 8.9 |

Reading: correction history alone adds +34 (10+0.1) and +45 (60+0.6) to Stockfish 16. On top of WhiteBox 2 it adds about nothing at 10+0.1 and about +26 at 60+0.6. WhiteBox 2's evaluation keeps about half of its gain at 10+0.1 (40.4 / 75.6 = 0.53, 95% interval 0.43 to 0.64) and about two thirds at 60+0.6 (49.6 / 74.5 = 0.67, 0.55 to 0.78) once correction history is in both engines. The two ideas partly overlap: together they give about three quarters of the sum of their separate gains. One plausible reason, not tested: WhiteBox 2's evaluation was fitted to Stockfish 19's, so it leaves less static-evaluation error for correction history to correct.

## Method

- **Engines.** All four engines (Stockfish 16 classical, WhiteBox 2, Stockfish 16 + correction history, WhiteBox 2-CH) were built from clean trees, official sf_16 (68e1e9b3) plus one patch each, with no runtime switches, in one container image: Debian clang 19.1.7, `make all ARCH=x86-64-sse41-popcnt COMP=clang optimize=yes debug=no lto=no EXTRACXXFLAGS="-DNNUE_EMBEDDING_OFF -msse4.1 -mpopcnt -fno-fast-math"`. Every engine played with `Use NNUE=false`. The tested WhiteBox 2-CH binary was built from `WhiteBox2-CH-on-sf16.diff` alone, so its PGN tags say `Stockfish 16`; `WhiteBox2-CH-defaults.diff` changes only the UCI name and the `Use NNUE` default, and the bench is unchanged.
- **Benches** (`bench 16 1 13 default depth classical`): Stockfish 16 classical 3,684,832; WhiteBox 2 2,214,753; Stockfish 16 + correction history 3,106,983; WhiteBox 2-CH 2,484,021. Tested binary sha256s are in `summary.json`.
- **Speed.** Bench nodes per second relative to Stockfish 16 classical (6 interleaved samples): WhiteBox 2 0.84, Stockfish 16 + correction history 0.98, WhiteBox 2-CH 0.82. All clock results include this cost.
- **Harness.** Pinned fastchess 7fe3497e; UHO_Lichess_4852_v1 book, random order, colour-reversed pairs; draw adjudication at move 34 / 8 moves / 20 cp; no resign adjudication; fishtest's pinned statistics (d7567bda): pentanomial Elo and normalized-Elo SPRT with alpha = beta = 0.05 and overshoot correction. Each SPRT had its own seed.
- **Clocks.** Scaled to fishtest's 672,000 nps reference from one probe per clock, frozen before the first game: nominal 10+0.1 and 60+0.6 ran as 3.533+0.035 and 20.400+0.204. Threads=1; Hash 16 MB at 10+0.1 and 64 MB at 60+0.6.
- **Hardware.** x86-64 Linux cloud containers with four-core affinity (CPU model not exposed by the provider); four concurrent games per container at 10+0.1 and three at 60+0.6. These are not official fishtest workers: non-PGO SSE4.1 builds, cloud containers, and tests running concurrently.
- **Pre-registration.** Pairings, game counts, SPRT bounds, caps and the decision rule were written down before the first game. The 60+0.6 SPRT against WhiteBox 2 was continued past its cap as a separate, pre-registered test (see `SPRT.txt`). Intervals after a sequential stop are descriptive.
- **Audit.** All 50,172 games of the study (SPRTs and fixed matches) replay legally (6,510,021 plies), plus the 972 continuation games. For the four SPRTs published here, a fresh replay of the PGNs in `pgn/` found 2,475,491 legal plies, every pair sharing one opening FEN with colours reversed, and W/D/L, pentanomial counts, Elo and LLR identical to the result blocks. Endings: 14,712 normal and 4,336 adjudicated draws; no time forfeits, crashes or illegal moves.
