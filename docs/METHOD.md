# Method and limits

The task given to AI agents (Claude Code, Codex, Gemini and Grok) was to extract useful chess knowledge and test it in a classical engine. Stockfish 16 supplies the search and original handcrafted evaluator. The labeller is official Stockfish 19, commit `edb0d9db6731067ec50ce619ff372b463bc4dd5d`, with `nn-1a298aa575a0.nnue` (SHA-256 `1a298aa575a085434d29027978dc36867fe9c5bcea9376654b7a8eba1e52dfc2`). The network's CC0 terms permit reuse; in this project it supplies black-box position evaluations. No network coefficients are copied into the playing engine, and no network file is required at play time.

## Model

The table fitter predicts Stockfish 19's symmetrized static evaluation from Stockfish 16's evaluation plus explicit board features. Targets use the average of the original-turn and valid side-flipped evaluations, expressed from White's perspective. A phase-calibrated logistic loss maps internal evaluation units into probabilities: `k16 = 0.0044 - 0.0026*phase`, `k19 = 0.0033 - 0.0013*phase`, with phase from 0 to 1. Train/validation metadata is split by source game. Iterative data aggregation adds positions visited by earlier candidates.

w10 includes 18,734 middlegame/endgame Scores (74,936 coefficient bytes): own-king-zone piece-square terms, full-board pawn-pair relations, shelter and king-box terms, zero-mean board-state piece-square shifts, and corrections to existing classical terms. The coefficient file is a fitted classical model, not a neural-network parameter file. Coarse and fine tables are folded and rounded before deployment; runtime caches update the resulting scores incrementally.

The piece-pair extension learns bonuses indexed by two piece types, friendship/enmity and their relative file/rank offset. It excludes pawn-pawn pairs. The raw header has 8,640 slots with two signed 16-bit phase values; the symmetry-folded description has 3,948 identifiable slots. F uses the fit made against w8, shrunk to 70%, because refitting against w10 did not improve the clock result.

AClean changes 26 existing search/evaluation numbers. Its gain came from SPSA game-result tuning, not Stockfish 19 labels. Rounding its stored real-valued settings is part of the baking procedure. F includes the disclosed port of those constants to w10 plus pairs.

## Evidence

Confirmations used fixed game counts, fresh colour-paired openings, one engine thread and 16 MiB hash, with NNUE disabled. Short and long clock matches are distinct experiments. The release recalculates Elo and its interval from paired outcomes, checks binary hashes for consistency within each claim and verifies the PGNs against the result JSON. The interval uses a normal approximation for the mean score per opening pair, transformed through `400*log10(s/(1-s))`; it is not an SPRT result.

Opening freshness and single-look selection were recorded by the original studies. The release preserves the actual books, outcomes, hashes and all completed game archives, but excludes agent conversations and infrastructure logs. Cross-study absolute ratings and sums of gains are not claimed. The historical +68.58 versus T3254 must not be described as a measured +68.58 versus plain Stockfish 16.

## Negative results

The outcome archives include unsuccessful candidates and screens. In particular, adding the separate material/rank-file correction on top of w10 plus pairs lost about 11.4 Elo; it was excluded from F. Refitting pairs on w10 did not measurably beat the w8 fit. AClean alone had a modest confirmed gain on T3254; its screen on top of w10 plus pairs was uncertain. Adding individual fitted improvements does not make their Elo gains additive.

These tables are inspectable empirical corrections. Improved agreement with a neural evaluator or a positive engine result does not establish a novel human chess principle. Large matched games establish the stated engine comparisons; small release replays establish reproducibility of the pipeline only.
