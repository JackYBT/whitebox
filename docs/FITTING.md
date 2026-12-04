The headline compact model has [separate fitting instructions](FITTING-COMPACT.md).

# Reproduce the secondary net-zone model

The exact source and table reconstruction needs no extra Python packages:

```sh
python3 tools/check_mechanistic.py
```

It runs the original header generator on `kz16_l0.1_g7_dag1.txt`, zone map `zmap_k16.txt`, scale 0.8 and minimum cell count 30. The generated header must match `tables/NetZones/mechkz.h` byte for byte. It then regenerates the secondary WhiteBox-NetZones engine modifications from T3254 and compares every source file with the submitted patch chain.

Expand and verify the original fitting inputs:

```sh
python3 tools/unpack_data.py
```

`data/unpacked/gemini/corpus_v7` is the 1,400,000-row corpus. `data/unpacked/mechanistic/dag1` contains 211,508 additional rows. Each prefix has `.fens`, `_meta.tsv`, `_sf16.bin` (56 little-endian int32 values per row), and `_sf19.bin` (16 little-endian int32 values per row). Original per-game split metadata is authoritative. Raw and compressed hashes are recorded in `INPUT-PROVENANCE.json`; all input rows retain their original order.

With the tools built:

```sh
build/bin/fitkz data/unpacked/gemini/corpus_v7,data/unpacked/mechanistic/dag1 fitting/mechanistic/fits/zmap_k16.txt refit.txt 0.1 40 7
python3 tools/fit_smoke.py
```

The full fit uses 40 epochs, L2 setting 0.1 and group mask 7: king zones, enemy-queen split and pawn pairs. The smoke check runs the real fitter for two epochs on 1,024 fixed rows. A new numerical fit may differ across compilers; only reconstruction from the archived fit is required to reproduce the shipped integers exactly. New fit strength must be measured again.

The original generator is `fitting/mechanistic/tools/mkengine.py`. Its `header()` function is used by the reconstruction check. Its CLI can generate additional source trees after a clean base tree is materialized under `fitting/mechanistic/trees/`. `extract_dag.py` retains the original sampling method; use the supplied final metadata rather than regenerating splits from differently named PGN files.

For additional labels, `tools/fetch_labeler.py` optionally downloads and builds the pinned official Stockfish 19 and verifies its CC0 net. Set `SF19_ENGINE` to the executable, arrange for its network to be discoverable, and use `fitting/mechanistic/tools/label_sf19.py`. Optional research helpers use NumPy (`fitting/requirements.txt`) and the bundled `vendor/chess` via `PYTHONPATH=vendor`. They are not needed to build or replay WhiteBox.

The optional `later/` directory has separate, complete instructions and inputs for w10, pair fitting, F composition and AClean. Its historical claims do not apply to the mechanistic build.
