# WhiteBox

WhiteBox is a classical chess engine based on Stockfish 16, released under GPLv3. AI agents (Claude Code, Codex, Gemini and Grok) were given one goal: extract useful knowledge from a stronger neural chess engine and test whether explicit classical evaluation terms improve play.

The headline compact model combines castled-wing piece placement, pawn relations and king-pawn geometry, six game phases, and queen-conditioned mobility. It stores **6,902 fitted entries, 6,269 nonzero**, with no king-zone-specific fitted piece-square tables. Stockfish 19's internal structure informed the features; its position evaluations supplied the fitting targets. No neural network runs inside WhiteBox.

**About +40 Elo over Stockfish 16 classical, and +31 at the longer clock.** The frozen `W4_10_CW_PH6_ZMOB` model completed four pre-registered, single-look confirmations:

| WhiteBox comparison | Games | Elo gain, 95% interval |
|---|---:|---:|
| Stockfish 16 classical, 10+0.1 | 4,000 | +39.78 [33.41, 46.18] |
| Stockfish 16 classical, 60+0.6 | 1,000 | +31.35 [20.43, 42.34] |
| T3254, 10+0.1 | 8,000 | +36.31 [31.84, 40.79] |
| T3254, 60+0.6 | 1,000 | +25.76 [14.71, 36.86] |

All 14,000 games were independently replayed from the included PGNs. No game was aborted or lost on time. Both engines use NNUE off, one thread and 16 MiB hash; clocks are seconds plus seconds per move. These are named-opponent results, not absolute ratings. Historical speed was 0.921 times T3254; the clock results include that cost.

## Build and replay

Requirements: Python 3.9+, a C++17 compiler, `make`, and `patch`. Builds, stored-table reconstruction and match replay need no network, Python package installation or credential.

```sh
python3 tools/reproduce.py
```

This builds the compact WhiteBox player, its T3254 opponent and the bundled match runner, then plays eight games at 10+0.1 on colour-paired openings. Reports and legally replayed PGNs are written to `replay/`. Eight games check the pipeline and cannot establish an Elo gain.

```sh
python3 tools/build.py --all
python3 tools/check_compact.py
python3 tools/check_mechanistic.py
python3 tools/cleanroom.py ../whitebox-cleanroom --pairs 1
```

The clean-room command copies the release without history or compiled outputs, rebuilds every included engine and fitting tool, reconstructs the deployed tables, and replays short matches. The optional Stockfish 19 inspector requires a C++20 compiler; the player and fitting tools require C++17.

## Secondary interpretability-guided result

`WhiteBox-NetZones` is the earlier 29,801-nonzero-value king-zone model. Its net-derived grouping contributed about +2 to +6 Elo over geometric grouping; most strength came from the king-conditioned model itself. Its completed historical confirmations are:

| Comparison | Games | Elo gain, 95% interval |
|---|---:|---:|
| NetZones vs T3254, 10+0.1 | 8,000 | +40.04 [35.83, 44.27] |
| NetZones vs T3254, 60+0.6 | 1,000 | +29.60 [19.43, 39.83] |
| NetZones vs Stockfish 16 classical, 10+0.1 | 4,000 | +54.38 [48.44, 60.35] |
| NetZones vs Stockfish 16 classical, 60+0.6 | 592 | +33.56 [21.28, 45.91] |

These numbers describe NetZones, not the compact build. The 592-game run stopped at its budget before its planned 1,000 games. Clocks are seconds plus seconds per move; all comparisons disable NNUE and use one thread, 16 MiB hash and reversed-colour opening pairs. T3254 is Stockfish 16 classical plus the disclosed material-dependent tempo calibration.

```sh
python3 tools/reproduce.py --variant WhiteBox-NetZones --output replay-netzones
```

This is a small replay of a completed confirmation protocol, not a new Elo confirmation.

The complete layout's self-contained `later/` directory preserves the stronger earlier F/w10 fitted-table experiments, their full data and evidence. The mechanistic-only layout omits it. [Build instructions](docs/BUILD.md), [method](docs/METHOD.md), [fitting](docs/FITTING.md), [discovery](docs/DISCOVERY.md), [claims](docs/CLAIMS.md), and [licensing](NOTICE.md) explain the distinctions. `CHECKSUMS.sha256` covers the release files. WhiteBox is a modified derivative and is not endorsed by the Stockfish project.
