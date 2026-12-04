# Reproduce the compact model

The frozen fit is `fitting/compact/fits/W4_10_CW_PH6_ZMOB.json`. Its blocks are base piece-square corrections, symmetric pawn pairs, king-wing pawn pairs, queen-conditioned king terms, castled-wing terms, king-pawn geometry, queen-conditioned mobility and six phase-dependent piece-square corrections. King-zone-specific blocks are absent. There are 3,451 slots with middlegame/endgame values, 6,902 stored entries and 6,269 nonzero integers. Expanded runtime lookup arrays and executable size are larger than this fitted parameter count.

```sh
python3 tools/check_compact.py
```

This uses the original generator to reproduce `tables/WhiteBox/mech_v2.h` byte for byte, then regenerates and compares every engine source file with the submitted patch chain. It does not refit or use a neural network.

Build the original fitter and three feature extractors after the engines:

```sh
python3 tools/build.py --all
python3 tools/build_compact_tools.py
python3 tools/prepare_compact_data.py --smoke
```

The smoke uses 1,024 frozen corpus rows, runs all three extractors and the real L-BFGS fitter, and checks the model dimension. It produces a new fit with no strength claim. The extractors use T3254 objects and the original evaluation-term hook; integer feature prefixes are checked against the archived original. This pipeline has no Python package or network dependency.

For a full numerical refit, expand the supplied position corpus and labels, regenerate the CSR features, and select the frozen recipe:

```sh
python3 tools/unpack_data.py
python3 tools/prepare_compact_data.py --output build-compact-data
```

The generated sparse matrices total about 1.2 GiB and are reproducible intermediates, so they are not duplicated in the source release. `fitting/compact/GENERATED-DATA.json` records every original raw size and SHA-256. They all derive from the bundled 1.4-million-position corpus. Use `--check-archived-hashes` to request strict hash comparison; compiler floating-point differences can change the base-evaluation float stream, while integer board features should reproduce exactly.

The original row of `fitting/compact/analysis/wave4_specs.tsv` selects blocks `0,1,2,3,4,7,15,17`, regularization `1e-10 / 1.5e-10 / 1.5e-10` and scale `0.92`. Copy that single tab-separated row into a new specs file and change its output column to a new JSON filename, then run:

```sh
build-compact-tools/fit_compact build-compact-data/v7v2 build-compact-data/v7v3_extra build-compact-data/v7v4_extra data/unpacked/gemini new-specs.tsv
```

The original fitter uses four threads. A fresh fit can differ in floating-point reductions and rounding; exact regeneration of the shipped integer model uses its archived JSON. New fit strength requires new games. Supporting discovery notes describe the network observations that suggested the features; the player coefficients come from output-label regression. No Stockfish 19 neural weights are copied into the player.

Historical JSON description fields preserve design-time speed estimates. Measured speed is recorded separately in `evidence/compact/nps.json`.
