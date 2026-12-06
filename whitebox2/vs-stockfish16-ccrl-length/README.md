# WhiteBox 2 vs Stockfish 16 classical, CCRL 40/15-like (40 moves / 15 min repeating)

400 games: WhiteBox 2 (official Stockfish sf_16 source + `engines/WhiteBox2-FINAL.diff`, classical evaluation) vs official Stockfish 16. Both engines play with `Use NNUE=false`, 1 thread, Hash 256 MiB, ponder off.

**Result: WhiteBox 2 56 wins, 331 draws, 13 losses. Elo +37.5 [95% CI +25.6, +49.4]. Pentanomial 0/7/143/50/0 over 200 colour-reversed pairs.**

- `engines/build.sh`: builds both engines and fastchess (7fe3497e) from source (Stockfish tag sf_16, clang, SSE4.1+POPCNT, no network embedded).
- `openings-8moves_v3-sample200.epd`: 200 balanced openings sampled from 8moves_v3.pgn (official-stockfish/books) by `make_openings.py` (seed 20261206). Each opening is played with both colours.
- `pgn/`: every game, with per-move eval, depth and time comments.
- `logs/`: every fastchess output (one opening pair per batch).
- `summary.json`: exact command, binary SHA-256s, benches, nodes/sec, CPU types, W/D/L, pentanomial, Elo + CI, PGN hash.

Differences from CCRL 40/15: the clock is wall time on cloud CPUs (mostly AMD EPYC Zen 3) and is **not scaled** to CCRL's i7-4770K reference. Openings come from a generic balanced book, not CCRL's own. No endgame tablebases are used. Games are adjudicated as draws after move 34 once |eval| <= 20 cp for 8 moves.

Per-pair command (start = 1..200):

```
fastchess -testEnv -recover -repeat -games 2 -rounds 1 -ratinginterval 0 -scoreinterval 0 -autosaveinterval 0 \
  -report penta=true -pgnout file=games.pgn append=false -srand 202612060000 \
  -draw movenumber=34 movecount=8 score=20 -variant standard -concurrency 2 \
  -openings file=8moves-200.epd format=epd order=sequential start=<start> \
  -engine name=F cmd=F tc=40/900 proto=uci option.Threads=1 option.Hash=256 "option.Move Overhead=10" option.Ponder=false "option.Use NNUE=false" \
  -engine name=sf16 cmd=sf16 tc=40/900 proto=uci option.Threads=1 option.Hash=256 "option.Move Overhead=10" option.Ponder=false "option.Use NNUE=false"
```

Elo is logistic, and the 95% CI uses the pentanomial normal approximation.
