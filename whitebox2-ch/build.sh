#!/bin/sh
# Build WhiteBox 2-CH: official Stockfish 16 (sf_16, 68e1e9b3) + WhiteBox2-CH-on-sf16.diff (WhiteBox 2 + Stockfish 19
# correction history) + WhiteBox2-CH-defaults.diff (UCI name "WhiteBox 2-CH", Use NNUE defaults to false; no eval/search change).
# Usage: whitebox2-ch/build.sh [ARCH]   (default: apple-silicon on arm64 macOS, armv8 on other arm64, else x86-64-sse41-popcnt)
# Uses the pristine Stockfish 16 source bundled in later/engine/stockfish16; no network access needed.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
OUT="$HERE/build"
if [ $# -ge 1 ]; then ARCH=$1
elif [ "$(uname -m)" = arm64 ] && [ "$(uname -s)" = Darwin ]; then ARCH=apple-silicon
elif [ "$(uname -m)" = arm64 ] || [ "$(uname -m)" = aarch64 ]; then ARCH=armv8
else ARCH=x86-64-sse41-popcnt; fi
rm -rf "$OUT"
mkdir -p "$OUT"
cp -R "$ROOT/later/engine/stockfish16/src" "$OUT/src"
cp "$ROOT/later/engine/stockfish16/AUTHORS" "$OUT/AUTHORS"
(cd "$OUT" && patch -p1 --batch --forward -s < "$HERE/WhiteBox2-CH-on-sf16.diff")
(cd "$OUT" && patch -p1 --batch --forward -s < "$HERE/WhiteBox2-CH-defaults.diff")
(cd "$OUT/src" && make -j4 all ARCH="$ARCH" EXTRACXXFLAGS="-DNNUE_EMBEDDING_OFF" > "$OUT/make.log" 2>&1) || { tail -30 "$OUT/make.log"; exit 1; }
cp "$OUT/src/stockfish" "$OUT/whitebox2-ch"
NODES=$("$OUT/whitebox2-ch" bench 16 1 13 default depth classical 2>&1 | awk '/Nodes searched/ {print $4}')
echo "Built $OUT/whitebox2-ch"
echo "Classical bench: $NODES (expected 2484021)"
[ "$NODES" = 2484021 ]
