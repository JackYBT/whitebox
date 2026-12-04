# Reproduce the secondary net-zone discovery

The analysis reads internal neural quantities for discovery; the player uses explicit fitted tables. The stored `effective.f64` response tensor is a laboratory intermediate, not a neural network or a set of player coefficients. Its axes are 32 half-mirrored king buckets, 11 piece planes, 64 squares and 8 network material buckets.

For each king bucket and piece-square feature:

```
effective = linear_PSQT / 32 + feature_transformer_weights @ mean_output_Jacobian
mean_output_Jacobian = (mean_J_stm - mean_J_nonstm) / 2
```

The Jacobian is estimated on quiet positions in the included 40,000-position discovery sample. The 100,000-position occupancy sample weights frequently occupied piece squares and king squares. Middle-game responses average network buckets 5–7; endgame responses average 1–3. Frequency-weighted k-means uses seed 0 and 64 restarts. The number of zones was selected by clock screens, not by an unambiguous clustering elbow.

With NumPy installed in a project environment:

```sh
python3 fitting/mechanistic/tools/zones.py --out build-zones
```

This starts from the stored responses and reproduces the zone discovery without a network download. The 16-zone grouping is verified against both the original labels and the deployed canonical map. Zone IDs may be relabelled without changing the grouping. SciPy is optional for an earlier Ward-clustering diagnostic; it does not affect the selected frequency-weighted result.

The pinned official SF19 source is bundled under `analysis/stockfish19/`, so the inspector itself builds offline with a C++20 compiler. To recreate the response tensor, optionally fetch the verified CC0 network and build the inspector:

```sh
python3 tools/fetch_labeler.py
python3 tools/build_inspector.py
build-inspector/mech_inspector dump build-labeler/nn-1a298aa575a0.nnue build-weight-dump
python3 tools/prepare_discovery.py build-weight-dump --output build-effective.f64
```

The dump must match the pinned raw input hashes in `fitting/mechanistic/discovery/INPUTS.json`. `prepare_discovery.py` uses the stored mean Jacobian. Matrix-product reductions can differ across BLAS implementations; it checks relative tolerance 1e-5 and absolute tolerance 1e-4. Exact grouping reconstruction from the archived response tensor is checked separately.

The original inspector can also regenerate the mean Jacobian, using the included discovery positions:

```sh
build-inspector/mech_inspector analyze build-labeler/nn-1a298aa575a0.nnue fitting/mechanistic/discovery/jacobian.fens build-jacobian 4
```

The command writes `build-jacobian_J_quiet.f64` and additional diagnostic arrays. Parallel sums may differ in their last floating-point digits. This optional full neural-analysis stage is not needed to build, play, regenerate the integer player tables, or reproduce the clustering from stored responses. Release verification states explicitly which stages were actually rerun.
