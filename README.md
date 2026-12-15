# WhiteBox

## WhiteBox 2-CH

**WhiteBox 2-CH is WhiteBox 2 plus one search idea ported from Stockfish 19: static-evaluation correction history. Like WhiteBox 2, it runs no neural network at play time. Against untouched Stockfish 16 classical it passed fishtest-style SPRTs at +86.4 ± 11.4 Elo (10+0.1) and +90.2 ± 10.5 Elo (60+0.6). Against WhiteBox 2 it is stronger at the long clock (+25.6 ± 6.0 Elo, SPRT passed) and level at the short one (+3.4 ± 3.7, no decision after 12,000 games). That makes it the strongest classical engine we have measured, with one caveat: its edge over WhiteBox 2 appears only at the long clock.**

Correction history keeps running records, during the game, of how far search results land from the static evaluation, keyed by pawn structure, the placement of knights and bishops, each side's non-pawn pieces, and the previous move. It adds that learned correction to the evaluation that search uses. The evaluation function itself is unchanged; the weights and update rates are Stockfish 19's.

| WhiteBox 2-CH vs | Clock, test | Games | W / D / L | Elo, 95% interval | Result |
|---|---|---:|---:|---:|---|
| Stockfish 16 classical | 10+0.1, SPRT [0, 2] | 1,600 | 704 / 582 / 314 | +86.4 ± 11.4 | passed, LLR 2.93 |
| Stockfish 16 classical | 60+0.6, SPRT [0.5, 2.5] | 1,476 | 603 / 645 / 228 | +90.2 ± 10.5 | passed, LLR 2.94 |
| WhiteBox 2 | 10+0.1, SPRT [0, 2] | 12,000 | 3,456 / 5,206 / 3,338 | +3.4 ± 3.7 | no decision at the 12,000-game cap, LLR 0.94 |
| WhiteBox 2 | 60+0.6, SPRT [0.5, 2.5] | 3,972 | 1,189 / 1,886 / 897 | +25.6 ± 6.0 | passed, LLR 2.94 |

The 60+0.6 test against WhiteBox 2 first stopped undecided at its pre-set 3,000-game cap (+23.2 ± 6.9, LLR 2.02 of the 2.94 needed). It was then continued on the same openings, seed and binaries, with the SPRT bounds as the only stopping rule, and passed after 972 more games.

Against the six-engine classical field (Stockfish 11, Stockfish 12 NNUE off, Berserk 4.7 HCE, Ethereal 12.50, Xiphos 0.6, Weiss 2.0), WhiteBox 2-CH's gain over Stockfish 16 classical is **+52.2 [+42.6, +61.6]** Elo at 10+0.1 and **+65.7 [+49.0, +82.8]** at 60+0.6. WhiteBox 2 gained +55.3 and +46.8 in the same run, so the field does not separate the two engines at either clock: −3.2 [−12.2, +5.5] at 10+0.1 and +18.8 [0.0, +37.9] at 60+0.6. As with WhiteBox 2, these field gains are smaller than the direct margins against Stockfish 16. WhiteBox 2-CH outscored every engine in the field at both clocks.

Same harness as WhiteBox 2: UHO_Lichess_4852_v1 openings, colour-reversed pairs, one thread, `Use NNUE=false`, fishtest's statistics, clocks scaled to fishtest's reference speed (3.533+0.035 and 20.400+0.204 on the test machines), x86-64 cloud containers. These are independent fishtest-style runs, not official fishtest. WhiteBox 2-CH runs at about 0.82 times the speed (nodes per second) of Stockfish 16 classical (WhiteBox 2: 0.84); all clock results include that cost. Classical bench 2,484,021. Details: [SPRT result blocks](whitebox2-ch/evidence/SPRT.txt), [all 19,048 SPRT games](whitebox2-ch/evidence/pgn/), [six-engine field](whitebox2-ch/evidence/FIELD.md), [method and fixed-length matches](whitebox2-ch/evidence/README.md).

```sh
whitebox2-ch/build.sh         # optional argument: Stockfish ARCH, e.g. x86-64-avx2
```

This copies the bundled Stockfish 16 source, applies [`whitebox2-ch/WhiteBox2-CH-on-sf16.diff`](whitebox2-ch/WhiteBox2-CH-on-sf16.diff) (WhiteBox 2 plus correction history, against `sf_16`) and [`whitebox2-ch/WhiteBox2-CH-defaults.diff`](whitebox2-ch/WhiteBox2-CH-defaults.diff) (UCI name `WhiteBox 2-CH`, `Use NNUE` off by default; no evaluation or search change), builds `whitebox2-ch/build/whitebox2-ch`, and checks that `bench 16 1 13 default depth classical` searches exactly 2,484,021 nodes. [`whitebox2-ch/CH-on-WhiteBox2.diff`](whitebox2-ch/CH-on-WhiteBox2.diff) shows the correction-history change alone, on top of WhiteBox 2. The matches above were played with the engine patch and `Use NNUE=false` set explicitly.

## WhiteBox 2

**WhiteBox 2 is Stockfish 16 with its neural network switched off and its hand-written evaluation replaced by fitted tables distilled from Stockfish 19's NNUE. No neural network runs at play time. Against untouched Stockfish 16 classical it passed fishtest-style SPRTs at +69.5 ± 10.4 Elo (10+0.1) and +63.0 ± 8.9 Elo (60+0.6), and scored +72.3 ± 11.9 Elo over 1,000 games at 180+1.8. Against Stockfish 11, the last Stockfish before NNUE, it scored +107.5 [+93.4, +121.6] Elo at 10+0.1 and +103.7 [+77.3, +130.2] at 60+0.6.**

### At CCRL-length games

At CCRL-length games (40 moves/15 min, 1 thread, 256 MiB hash, balanced 8-move openings, colour-reversed), WhiteBox 2 scored **+37.5 Elo [+25.6, +49.4]** over Stockfish 16 classical in 400 games (**56 / 331 / 13**). By opening pair it won 50, tied 143 and lost 7. [All games, logs and settings](whitebox2/vs-stockfish16-ccrl-length/).

Notes: the draw rate is 83%, so the margin is smaller than at 10+0.1. The openings (200 balanced positions from 8moves_v3, each played with both colours) differ from the UHO openings of the 10+0.1 runs, so this run does not separate a clock effect from an opening effect. The clock is wall time on cloud CPUs, not scaled to CCRL's reference CPU. There were no tablebases. Both engines ran with `Use NNUE=false`.

### vs every Stockfish with its neural net off

| Opponent (official release, `Use NNUE=false`) | WhiteBox 2 W / D / L | Elo, 95% interval | PGN |
|---|---|---:|---|
| Stockfish 11 (classical only) | 427 / 420 / 153 | **+97.7 [+84.2, +111.5]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf11.pgn) |
| Stockfish 12 | 436 / 406 / 158 | **+99.2 [+85.7, +113.0]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf12.pgn) |
| Stockfish 13 | 448 / 408 / 144 | **+109.1 [+94.8, +123.7]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf13.pgn) |
| Stockfish 14 | 463 / 405 / 132 | **+119.5 [+105.2, +134.2]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf14.pgn) |
| Stockfish 15 | 423 / 414 / 163 | **+92.5 [+78.9, +106.3]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf15.pgn) |
| Stockfish 15.1 | 395 / 441 / 164 | **+81.7 [+68.8, +94.9]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf151.pgn) |
| Stockfish 16 | 385 / 418 / 197 | **+66.1 [+52.4, +80.0]** | [games](whitebox2/vs-stockfish11-16/pgn/F-vs-sf16.pgn) |

1,000 games per opponent at 10+0.1, one thread and 16 MiB hash, on 500 UHO openings played with both colours. Elo is logistic, with a pentanomial 95% interval. This is a separate run from the matches quoted above, so its Stockfish 11 and Stockfish 16 margins differ slightly from those numbers but fall within their intervals. Logs, engine builds, hashes and benches are in [`whitebox2/vs-stockfish11-16/`](whitebox2/vs-stockfish11-16/).

### Against full-strength Stockfish 19 (neural net on)

WhiteBox 2 is far weaker than modern neural Stockfish. Against official Stockfish 19 (default net, no strength limit) over 1,000 games it scored **+5 =275 −720**, or **−311.8 Elo [−329.1, −295.6]**. It won 5 of 1,000 games, all by checkmate:

[opening 96 (white)](whitebox2/vs-stockfish19/wins/opening096-F-white.pgn) · [opening 127 (white)](whitebox2/vs-stockfish19/wins/opening127-F-white.pgn) · [opening 236 (black)](whitebox2/vs-stockfish19/wins/opening236-F-black.pgn) · [opening 376 (white)](whitebox2/vs-stockfish19/wins/opening376-F-white.pgn) · [opening 458 (white)](whitebox2/vs-stockfish19/wins/opening458-F-white.pgn)

These are every win, not a selection. Every game, fastchess log, opening, command and hash: [`whitebox2/vs-stockfish19/`](whitebox2/vs-stockfish19/).

Caveats: 10+0.1, one thread and 16 MiB hash per engine, on one cloud CPU type; the gap depends on clock and hardware. The 500 UHO openings are imbalanced by design, and each was played with both colours, which cancels that bias in the score. WhiteBox 2 won no opening pair: each of its 5 wins was paired with a loss from the same opening with colours reversed. Elo is logistic, with a pentanomial 95% interval over 500 pairs. In these games WhiteBox 2 ran the engine patch with `Use NNUE=false` set explicitly.

**These games are not the CCRL setup.** Stockfish 19's familiar rating of about 3,600 comes from the [CCRL 40/15 list](https://computerchess.org.uk/ccrl/4040/), where the single-CPU Stockfish 19 64-bit entry is 3,628 (the 4-CPU entry is 3,649; list dated 2026-12-04). Both engines here played under identical conditions, and Stockfish 19 had its default net and no strength limit. At this fast clock and setup, though, neither engine plays at its CCRL-list level. The 3,628 figure describes Stockfish 19 under CCRL conditions, not in these games.

| Conditions | CCRL 40/15 ([rules](https://computerchess.org.uk/ccrl/4040/about.html)) | These games |
|---|---|---|
| Clock | 40 moves in 15 minutes, "repeating", scaled to "an Intel i7-4770k" | 10 s + 0.1 s per move, wall clock |
| Hardware | Reference-scaled (Stockfish 10 benchmark) | One cloud CPU type, four games per four-core container |
| Threads | 1 CPU (single-CPU list) or 4 CPUs | 1 thread per engine |
| Hash | "256 or 512 MB" (up to four times that for 4-CPU engines) | 16 MiB per engine |
| Ponder | "OFF" | off |
| Tablebases | 4-, 5- or 6-piece | none |
| Openings | Book lines up to 12 moves per side | 500 UHO positions (imbalanced by design), each played with both colours |

The evaluation is about 27,400 readable middlegame/endgame table entries (54,774 numbers): w10 piece/pawn/king tables, a piece-pair table, plus 26 retuned Stockfish 16 search and evaluation-scale constants. Every table value was fitted to Stockfish 19's static evaluations of positions, treated as a black box; no network weights are copied and no Stockfish 17+ search code is used. AI agents (Claude Code, Codex, Gemini and Grok) did the extraction, fitting and testing.

| WhiteBox 2 vs Stockfish 16 classical | Games | Elo, 95% interval | Result |
|---|---:|---:|---|
| STC 10+0.1, SPRT [0, 2] | 1,920 | +69.5 ± 10.4 | passed, LLR 2.96 |
| LTC 60+0.6, SPRT [0.5, 2.5] | 1,890 | +63.0 ± 8.9 | passed, LLR 2.95 |
| VLTC 180+1.8, fixed games | 1,000 | +72.3 ± 11.9 | W/D/L 352/501/147 |

Head-to-head margins against a parent overstate general strength. Against a common field of six classical engines (Stockfish 11, Stockfish 12 NNUE off, Berserk 4.7 HCE, Ethereal 12.50, Xiphos 0.6, Weiss 2.0), WhiteBox 2's gain over Stockfish 16 classical is smaller: **+54.0 [+44.5, +62.9]** and +55.3 [+46.4, +64.4] Elo at 10+0.1 in two independent runs, and +22.8 [+5.4, +40.5] and +46.8 [+26.6, +65.2] at 60+0.6. WhiteBox 2 outscored every engine in that field at both clocks in both runs. Closed and neural engines were not tested.

All engines: one thread, `Use NNUE=false`, no tablebases. Classical bench 2,214,753. WhiteBox 2 runs at about 0.82 times the speed (nodes per second) of T3254 (Stockfish 16 classical plus a small disclosed tempo calibration); all clock results include that cost. Details, methods and limits: [SPRT result block](whitebox2/evidence/SPRT-vs-SF16.txt), [six-engine field](whitebox2/evidence/FIELD.md), [evidence notes](whitebox2/evidence/README.md).

### Build

Requirements: a C++17 compiler, `make` and `patch`. No network access or neural-network file is needed.

```sh
whitebox2/build.sh            # optional argument: Stockfish ARCH, e.g. x86-64-avx2
```

This copies the bundled, unmodified Stockfish 16 source (`later/engine/stockfish16`, identical to tag `sf_16`, commit 68e1e9b3), applies [`whitebox2/WhiteBox2-on-sf16.diff`](whitebox2/WhiteBox2-on-sf16.diff) (the engine) and [`whitebox2/WhiteBox2-defaults.diff`](whitebox2/WhiteBox2-defaults.diff) (UCI name `WhiteBox 2`, `Use NNUE` off by default; no evaluation or search change), builds `whitebox2/build/whitebox2`, and checks that `bench 16 1 13 default depth classical` searches exactly 2,214,753 nodes. Equivalent by hand:

```sh
git clone --branch sf_16 --depth 1 https://github.com/official-stockfish/Stockfish.git
cd Stockfish && patch -p1 < ../whitebox2/WhiteBox2-on-sf16.diff && patch -p1 < ../whitebox2/WhiteBox2-defaults.diff
cd src && make -j4 all ARCH=x86-64-sse41-popcnt EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF
./stockfish bench 16 1 13 default depth classical   # Nodes searched: 2214753
```

The engine identifies as `id name WhiteBox 2` and runs the classical evaluation by default (`info string classical evaluation enabled`); no network file is built in, downloaded or needed. Use the `classical` argument for bench as shown: Stockfish's default bench alternates evaluation modes. The match results above were played with the engine patch and `Use NNUE=false` set explicitly; the defaults patch changes only the name and that default.

### The game

[`whitebox2/games/queen-sacrifice.pgn`](whitebox2/games/queen-sacrifice.pgn): WhiteBox 2 (white) vs Stockfish 16 classical, from the STC SPRT (UHO book opening; machine-scaled STC clock of 3.9 s + 0.04 s per move). After 30...c4, WhiteBox 2 sacrifices its queen into a forced mate:

**31. Qh7+!! Nxh7 32. Bxh7+ Kh8 33. hxg7+ Qxg7 34. Nf7+ Rxf7 35. Rd8+ Rf8 36. Rxf8# 1-0**

One game is an illustration, not evidence; the strength claims rest on the matches above.

## WhiteBox v1 (mechanistic-interpretability predecessor)

WhiteBox v1 used Stockfish 19's internal structure to choose interpretable classical features. In the same fishtest-style harness it measured +42.9 ± 8.4 (STC), +28.8 ± 6.4 (LTC) and +30.0 ± 12.2 (VLTC) Elo over Stockfish 16 classical; in the six-engine field its gain was +19.0 [+9.7, +28.0] at 10+0.1 and +4.6 [-13.5, +22.9] at 60+0.6. Its original release notes follow.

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

### Build and replay v1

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

### Secondary interpretability-guided result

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

The self-contained `later/` directory holds WhiteBox 2's components (w10 tables, piece-pair table, AClean retune), their fitting code, the full 1.4-million-position corpus and earlier confirmations against T3254. The mechanistic-only layout omits it. [Build instructions](docs/BUILD.md), [method](docs/METHOD.md), [fitting](docs/FITTING.md), [discovery](docs/DISCOVERY.md), [claims](docs/CLAIMS.md), and [licensing](NOTICE.md) explain the distinctions. `CHECKSUMS.sha256` covers the release files. WhiteBox is a modified derivative and is not endorsed by the Stockfish project.
