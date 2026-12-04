# Build and replay

All examples run from the repository root. Python 3.9+, `make`, `patch`, and a C++17 compiler are required. The shipped chess Python package has no external dependency. Builds use at most four compiler jobs and run at reduced CPU priority.

## Linux

On Debian/Ubuntu, install build tools if needed:

```sh
sudo apt-get install build-essential clang python3 patch
python3 tools/build.py
```

The default on x86-64 is `ARCH=x86-64-sse41-popcnt`, requiring SSE4.1 and POPCNT. For older processors, pass `--arch x86-64`. Linux ARM64 defaults to `armv8`. To select specific builds:

```sh
python3 tools/build.py F t3254 w10 sf16 --jobs 4
```

## macOS

Install Apple's Command Line Tools with `xcode-select --install` if needed, then:

```sh
python3 tools/build.py
```

Apple Silicon defaults to `ARCH=apple-silicon`; Intel defaults to SSE4.1/POPCNT. The table accumulator has a scalar fallback on ARM. The native Apple Silicon build and short clock replay are covered by the release verification records.

## Output and source correspondence

`build/bin/` contains the executables; `build/src/` contains the complete materialized source for each. `build/BUILD.json` records architecture, compiler, job count and binary SHA-256 values. `build/logs/` contains compiler output. Choose a new `--out` directory for each build; existing source trees are never silently overwritten.

The wrapper uses `make all`, `optimize=yes`, `debug=no`, `lto=no`, `-DNNUE_EMBEDDING_OFF`, and `-fno-fast-math`. It removes only the obsolete clang option `-fexperimental-new-pass-manager`. Neural nets are not downloaded. `Use NNUE=false`, Threads=1 and Hash=16 MiB are also explicitly set for matches.

The historical Linux binary hashes in `evidence/CLAIMS.json` identify the tested originals. Recompiled binaries may differ with compiler, architecture and release naming. Exact source correspondence and table values are checked independently; matching an original binary hash is not asserted for a different toolchain.

## Earlier confirmed builds and tuning

```sh
python3 tools/build.py --all --out build-all
```

This builds sf16, t3254, w5, w8, w9, w10, F, aclean, pairs-t3254, pairs-w8, minimalist and the tunable engine. The tunable build is a research tool, not an additional confirmed strength claim.

## Verify and replay

```sh
python3 tools/verify_checksums.py
python3 tools/refold.py
python3 tools/check_components.py
python3 tools/fit_smoke.py
python3 tools/reproduce.py --skip-build --pairs 4 --tc 10+0.1
python3 tools/audit_results.py --replay
```

`refold.py` runs the original table folding functions with a small standard-library vector adapter and verifies the exact w10/F header bytes. `check_components.py` reconstructs F from w10, the 70% piece-pair fit and the AClean port, then compares every source file to the direct F patch chain. `fit_smoke.py` runs both original fitters on 1,024 fixed rows; this checks code execution, not final model quality.

For a fresh-directory, offline rebuild of every included engine and tool plus a short match:

```sh
python3 tools/cleanroom.py ../engine-cleanroom
```

The destination must not exist. This copies the release without Git history, environments or build products. Build and match need no network access. Full historical result auditing can take several minutes; full refitting can take much longer.
