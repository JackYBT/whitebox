# WhiteBox 2 vs Stockfish 11-16 (neural network off), 10+0.1

7,000 games: WhiteBox 2 (F = official Stockfish 16 source + WhiteBox2-FINAL.diff, classical evaluation) vs official Stockfish 11, 12, 13, 14, 15, 15.1 and 16. Stockfish 12-16 are played with `Use NNUE=false`, which selects their hand-crafted evaluation. 1,000 games per opponent (500 openings x both colours).

- `engines/build.sh`: builds every engine and fastchess from official source tarballs (Stockfish tags sf_11, sf_12, sf_13, sf_14, sf_15, sf_15.1, sf_16; fastchess 7fe3497e).
- `openings-STC-field.epd`: the 500 starting positions (a sample from UHO_Lichess_4852_v1, played in order, both colours).
- `pgn/`: every game, one file per opponent.
- `logs/`: every fastchess output (10 opening pairs per batch).
- `summary.json`: exact fastchess command template, binary SHA-256s, classical benches, per-opponent W/D/L, pentanomial counts, Elo + 95% CI, PGN hashes.

Per-batch command (start = 1, 11, ..., 491; opponent swapped per pairing):

```
fastchess -testEnv -recover -repeat -games 2 -rounds 10 -ratinginterval 0 -scoreinterval 0 -autosaveinterval 0 \
  -report penta=true -pgnout file=games.pgn append=false -srand 202612050202 \
  -draw movenumber=34 movecount=8 score=20 -variant standard -concurrency 4 \
  -openings file=STC-field.epd format=epd order=sequential plies=16 start=<start> \
  -engine name=F cmd=F tc=10+0.1 proto=uci option.Threads=1 option.Hash=16 "option.Move Overhead=10" option.Ponder=false "option.Use NNUE=false" \
  -engine name=<opp> cmd=<opp> tc=10+0.1 proto=uci option.Threads=1 option.Hash=16 "option.Move Overhead=10" option.Ponder=false "option.Use NNUE=false"
```

(Stockfish 11 has no `Use NNUE` option. It is purely classical.) Elo is logistic, and the 95% CI uses the pentanomial normal approximation over 500 pairs.
