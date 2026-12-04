# Reproduce the tables and tuning inputs

## Exact deployed coefficients

The engine patches include every deployed table. `tables/F/` contains w10's readable `sf19_tables.h`, the pair table and AClean's named constants. `tables/w10/` contains the w10 header. Rebuilding does not retrain them.

```sh
python3 tools/refold.py
python3 tools/check_components.py
```

The first command regenerates the w10 header byte for byte from `w10_ppfull_ph4bc_u50.bin` using the original folding code. The second independently composes w10 + the w8-fit pair table at 70% + the AClean port and compares all 62 source files to the submitted F patch chain. AClean's header is regenerated from its JSON settings using the original rounding and baking functions.

## Frozen training data

```sh
python3 tools/unpack_data.py
```

This expands lossless gzip inputs and verifies their original raw SHA-256 hashes. Plan for about 2 GiB of additional disk space. The FEN rows, labels, features and metadata have the same row ordering. The metadata preserves the original per-game split and should not be recomputed from renamed game files.

| Input | Layout per position |
|---|---|
| `gemini/corpus_v7.fens` | 1,400,000 FEN lines |
| `gemini/corpus_v7_meta.tsv` | Header, then index, game hash, validation flag, result, ply, quiet flag, material units, queen count |
| `gemini/corpus_v7_sf19.bin` | 16 little-endian int32 values, including original-turn and valid side-flipped static evaluations |
| `gemini/corpus_v7_sf16.bin` | 56 little-endian int32 values for classical terms, phase and scaling |
| `gemini/corpus_v7_cfeats.bin` | 230 little-endian int16 classical feature counts |
| `gemini/corpus_v7_w3coord.bin` | 128 little-endian int16 coordination features |
| `gemini/corpus_v7_d9.bin` | 6 little-endian int32 search-label fields; retained for earlier experiments, not the chosen static target |
| `pairs/v7_*_dump.bin` and `pairs/dag1_*_dump.bin` | 6 float32 values per base-engine evaluation dump |
| `pairs/dag1.*` | 160,042 additional pair-study positions, SF19 labels and split metadata |

`docs/INPUT-PROVENANCE.json` records original input hashes and lossless payload hashes. `CHECKSUMS.sha256` covers the final release files. Earlier ingestion scripts are retained for methodological provenance; the authoritative reproduction starting point is the bundled final corpus, not an attempt to re-extract it from a differently named historical directory tree.

## Refit w10

Build the tools first with `python3 tools/build.py`. From the repository root:

```sh
build/bin/train_tables_r4 0x139545d01beb pquiet 0.50 18 refit-w10.bin 0 2 data/unpacked/gemini/corpus_v7
python3 tools/refold.py --weights refit-w10.bin --output refit-w10.h
```

The mask selects 34,721 Scores before hierarchical folding. `0.50` corresponds to the fitter's `5e-10` L2 coefficient; 18 epochs use 16 minibatches per epoch. The last `2` zero-means the global piece-square families while leaving the king-zone family means free. Deployment folds parents into children, multiplies by 0.82 and rounds to integers. The original generators for waves 1–10, feature extractors, fitted weight files and table manifests are in `fitting/gemini/`.

This is a fresh numerical refit, so floating-point reductions and compiler differences can change coefficients. The release guarantees exact regeneration of the shipped integer tables from the stored fit, which is checked separately. A fresh fit's playing strength must be tested again.

## Refit the piece pairs

The final F pair table uses the w8 residual fit, not the alternative w10 residual fit. With the expanded data:

```sh
cd fitting/pairs
../../build/bin/fit_pairs 2 0 1e-10 200 refit-pairs ../../data/unpacked/pairs/v7,../../data/unpacked/pairs/dag1 champ
```

Scheme 2 is the exact file/rank-offset model; family 0 includes all supported pair types except pawn-pawn. There are 200 full-batch Adam steps. The returned header defaults to 100% scale; F deploys it at 70%. Stored results are in `fitting/pairs/fits/` and `fitting/stack/fits/`. The original patcher, bucket definitions, header generator and explanatory folding tools are included. `fitting/stack/tools/patch_aclean.py` supplies the AClean port.

## AClean

`fitting/aclean/params.json` defines 42 tunable parameters. The original three A/B/C SPSA histories and terminal states, fitted scale inputs and final AClean settings are included. The chosen A/C mean retained search and selected evaluation settings; other settings were restored to their classical defaults. After integer rounding, 26 constants differ from the baseline. `tools/rebuild_aclean.py` checks this derivation.

The fitted SF19 evaluation scales were an explored alternative; game-result tuning produced AClean's confirmed gain. Re-running stochastic game tuning does not reproduce identical trajectories or the original strength claim.

The release adapts the original update equations to a serial local backend, with a deterministic chain seed and no remote-service dependency:

```sh
python3 tools/build.py tune --out build-tune
cd fitting/aclean
SPSA_BIN=../../build-tune/bin python3 spsa.py NEW_CHAIN 32 6+0.06
```

This example plays 64 tuning games. Use a new chain name to avoid modifying the archived histories. Only one match runs at a time; each engine uses one thread. Final constants can be baked with `tools/bake.py` after creating the base tree expected by that historical helper. For exact shipped constants use the release component check above.

## Optional label regeneration

The included corpus already has its SF19 labels. To label additional positions, obtain official SF19 at the pinned commit and its network with `tools/fetch_labeler.py`; this optional command needs internet access and normal C++ build tools. Set `SF19_ENGINE` to the resulting executable and use the included `fitting/pairs/tools/label_sf19.py` with at most four workers. It drives the engine's evaluation output and never reads neural coefficients.

The optional NumPy-based research helpers can use Python 3.12 in a project environment with `pip install -r fitting/requirements.txt`; the build, stored-table reconstruction, fitting binaries, game replay and result auditing need no installed Python packages. The 1,024-row `tools/fit_smoke.py` check exercises the real fitters without rerunning the full research campaign.
