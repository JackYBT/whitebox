# WhiteBox — later table-based experiments

Readable chess evaluation tables fitted to Stockfish 19, running in Stockfish 16's classical evaluator and search. AI agents—Claude Code, Codex, Gemini and Grok—were given one goal: extract useful chess knowledge and test whether it improves classical chess play.

The strongest confirmed build, **F**, combines **w10**, a piece-pair table, and the **AClean** parameter retune. This is a Stockfish derivative, not an official Stockfish release. The product name is WhiteBox.

| Historical confirmation | Games | F Elo gain, 95% interval |
|---|---:|---:|
| F vs T3254, 10 seconds + 0.1 second/move | 8,000 | +68.58 [63.93, 73.26] |
| F vs T3254, 60 seconds + 0.6 second/move | 1,000 | +67.91 [56.59, 79.37] |
| F vs w10, 10 seconds + 0.1 second/move | 8,000 | +17.73 [13.85, 21.62] |
| F vs w10, 60 seconds + 0.6 second/move | 1,000 | +11.47 [2.50, 20.45] |

T3254 means Stockfish 16 classical plus the disclosed material-dependent tempo rule. These are direct comparisons against the named opponents, not absolute ratings or direct gains against unmodified Stockfish 16. F's measured speed was about 0.82× T3254; the clock results include that cost.

## Reproduce

Install Python 3.9+, a C++17 compiler, and `make`. No Python package installation, network download, neural net or API credential is needed for the build and match.

```sh
python3 tools/reproduce.py
```

This builds Stockfish 16 classical, T3254, w10, F, Fastchess and the two fitters, then plays eight games at 10+0.1 on four colour-paired openings from the historical F confirmation book. Output: `replay/RESULT.json` and `replay/games.pgn`. This small replay checks the experiment pipeline; it cannot confirm an Elo gain, and its score is expected to vary.

See [build instructions](docs/BUILD.md), [method and limits](docs/METHOD.md), [fitting reproduction](docs/FITTING.md), [all confirmed claims](docs/CLAIMS.md), [machine-readable results](evidence/CLAIMS.json), and [licensing notices](NOTICE.md).

## Included

- Complete Stockfish 16 source and the exact patch chains for F, w10 and earlier confirmed components.
- Readable middlegame/endgame tables, original fitting/generation programs, fitted coefficients and AClean tuning histories.
- The full 1.4-million-position corpus with Stockfish 19 labels, classical features, held-out split metadata and pair-table refit inputs, compressed losslessly.
- Opening books, compressed PGNs and result JSONL files for confirmations, screens, rejected combinations and measured negatives from the four component studies.
- Bundled Fastchess source and pure-Python chess code; independent reconstruction, checksum and game-audit tools.

Engine and release code are GPL-3.0-or-later; see [LICENSE](LICENSE). Retain all third-party notices. Stockfish 19's CC0 neural network is an optional black-box labeller only; no neural-network weights are included or needed to play.
