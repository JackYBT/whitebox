# WhiteBox

WhiteBox is a classical chess engine based on Stockfish 16, released under GPLv3. AI agents (Claude Code, Codex, Gemini and Grok) were given one goal: extract useful knowledge from a stronger neural chess engine and test whether explicit classical evaluation terms improve play.

The headline build uses king-conditioned piece-square tables, a queen-presence split, and pawn-pair terms. Stockfish 19's internal responses informed the feature structure; its position evaluations supplied the training targets. Every playing value was fitted to those targets. No neural network runs inside WhiteBox.

| Historical comparison | Games | Elo gain, 95% interval |
|---|---:|---:|
| WhiteBox vs Stockfish 16 classical, 10+0.1 | 4,000 | +54.38 [48.44, 60.35] |
| WhiteBox vs Stockfish 16 classical, 60+0.6 | 592 | +33.56 [21.28, 45.91] |
| WhiteBox vs T3254, 10+0.1 | 8,000 | +40.04 [35.83, 44.27] |
| WhiteBox vs T3254, 60+0.6 | 1,000 | +29.60 [19.43, 39.83] |

Clocks are seconds plus seconds per move. All comparisons disable NNUE, use one thread and 16 MiB hash, and pair each opening with reversed colours. T3254 adds the disclosed material-dependent tempo rule to Stockfish 16 classical. The 592-game run stopped at its compute budget; it was planned for 1,000 games. These are opponent-specific results, not absolute ratings. WhiteBox stores 29,801 nonzero fitted integers; measured speed was 0.944 times T3254.

## Build and replay

Requirements: Python 3.9+, a C++17 compiler, `make`, and `patch`. The player, match runner, stored-table reconstruction and short replay need no network, Python package installation or credential.

```sh
python3 tools/reproduce.py
```

This builds WhiteBox, its T3254 opponent and the bundled match runner, then plays eight games at 10+0.1 from the historical confirmation book. Results and legally replayed PGNs are written to `replay/`. The sample checks the pipeline; eight games cannot establish the reported Elo gain.

```sh
python3 tools/build.py --all
python3 tools/check_mechanistic.py
python3 tools/fit_smoke.py
python3 tools/cleanroom.py ../whitebox-cleanroom
```

The clean-room command copies the release without Git history or compiled outputs, rebuilds every included engine and fitter, reconstructs the deployed tables, and replays a short match. If the optional `later/` directory is present, its complete table-based F/w10 release is built and checked too. That separate directory preserves the earlier, stronger fitted-table experiments and their evidence; they are not the mechanistic headline build.

See [Linux and macOS builds](docs/BUILD.md), [method and limits](docs/METHOD.md), [fitting](docs/FITTING.md), [discovery](docs/DISCOVERY.md), [historical results](docs/CLAIMS.md), and [licensing](NOTICE.md). All claimed games, openings and result JSONs are included. `CHECKSUMS.sha256` records the release files. WhiteBox is a modified Stockfish derivative and is not endorsed by the Stockfish project.
