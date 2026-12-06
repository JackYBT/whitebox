# WhiteBox 2 vs Stockfish 19 (full strength), 1,000 games at 10+0.1

F (WhiteBox 2, classical, Stockfish 16 + engines/WhiteBox2-FINAL.diff, Use NNUE=false) vs official Stockfish 19 (sf_19, default net, no strength limit). Threads 1, Hash 16 MiB, Move Overhead 10 ms each; fastchess 7fe3497e; 500 openings from openings-STC-direct.epd (UHO_Lichess_4852_v1 sample), each played with both colours.

Result for F: 5 wins, 275 draws, 720 losses (14.25%). Elo F minus SF19: -311.8 [95% CI -329.1, -295.6], pentanomial normal approximation. Pentanomial (0,0.5,1,1.5,2): 226, 263, 11, 0, 0.

- pgn/: every game, one file per batch of 4 opening pairs.
- logs/: fastchess output per batch.
- wins/: every F win, with opening index and colour.
- summary.json: counts, terminations, command template, benches, binary/input SHA-256, UCI option dumps.
- engines/: build script and the WhiteBox 2 patch. Stockfish 16/19 sources and the SF19 net are official downloads (hashes in summary.json).
