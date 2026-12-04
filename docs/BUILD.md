# Linux and macOS builds

Use Python 3.9+, a C++17 compiler, GNU make or compatible make, and `patch`. On Linux, distribution packages for `g++` or `clang`, `make`, `patch`, and Python suffice. On macOS, install the Command Line Tools with `xcode-select --install`; Python is also required.

From the checkout root:

```sh
python3 tools/build.py --all --jobs 4
```

Executables are written to `build/bin/`; `build/BUILD.json` records compiler, architecture and SHA-256 hashes. The headline player is `build/bin/WhiteBox`. Both it and the secondary `build/bin/WhiteBox-NetZones` report UCI identity exactly `WhiteBox`, and `Use NNUE` defaults to false. The headline compact model is `W4_10_CW_PH6_ZMOB`. The secondary net-zone model applies `patches/NetZones-on-T3254.diff` after T3254. The source version is Stockfish `sf_16`, commit `68e1e9b3811e16cad014b590d7443b9063b3eb52`. WhiteBox applies `patches/T3254.diff`, then `patches/WhiteBox-on-T3254.diff`.

The default architecture is Apple Silicon on ARM macOS, ARMv8 on ARM Linux, and x86-64 SSE4.1/POPCNT on other systems. Override it with `--arch`, using a target supported by the bundled Stockfish Makefile. For portable older x86-64 systems use `--arch x86-64` and check the match runner's own compiler target. The build uses at most four compilation jobs, disables NNUE embedding, and removes one obsolete Clang flag through a small compiler adapter. It does not download a neural network.

```sh
printf 'uci\nisready\nquit\n' | build/bin/WhiteBox
python3 tools/reproduce.py --skip-build --pairs 4
python3 tools/reproduce.py --skip-build --opponent sf16 --output replay-sf16 --pairs 4
```

Each match uses one engine thread, 16 MiB hash and NNUE off. Use a new output directory for each build or match; tools refuse to overwrite existing experiments. The replay reports validate moves, clocks, game count and opposite-colour pairing. Tiny matches are pipeline checks.

For the optional earlier table-based engines, run `python3 tools/build.py --all` from `later/`. That directory is self-contained. It is excluded from the mechanistic-only layout, while the complete layout retains it.

The optional Stockfish 19 inspector and the full clean-room analysis check require a C++20 compiler; the WhiteBox player and its fitter require C++17. The pinned inspector source is bundled.

Build the original compact feature extractors and fitter with `python3 tools/build_compact_tools.py`, then run `python3 tools/prepare_compact_data.py --smoke`. See [compact fitting](FITTING-COMPACT.md).
