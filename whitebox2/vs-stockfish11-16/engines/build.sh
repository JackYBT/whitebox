#!/bin/bash
# Builds every engine from official source inside the game image. Same flags as the earlier classical gauntlet:
# clang, no LTO/PGO, NNUE embedding off (no network file is present; all games use Use NNUE=false).
set -e
I=/opt/inputs; B=/opt/bin; L=/opt/logs
mkdir -p $B $L /opt/t
chmod 755 $I/clang-compat
mk() { # name archive strip arch [patch]
  d=/opt/t/$1; mkdir -p $d
  if [ "$3" = 1 ]; then tar xzf $I/$2 -C $d --strip-components=1; else tar xzf $I/$2 -C $d; fi
  if [ -n "$5" ]; then (cd $d && patch --batch --forward -p1 < $I/$5 > $L/$1-patch.txt); fi
  cd $d/src
  make -j4 all ARCH=$4 COMP=clang optimize=yes debug=no lto=no CXX=$I/clang-compat \
    "EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF -msse4.1 -mpopcnt -fno-fast-math" > $L/$1.txt 2>&1 || (tail -40 $L/$1.txt; exit 1)
  cp stockfish $B/$1
}
mk F     stock.tar.gz  0 x86-64-sse41-popcnt FINAL.diff
mk sf16  stock.tar.gz  0 x86-64-sse41-popcnt
mk sf151 sf151.tar.gz  1 x86-64-sse41-popcnt
mk sf15  sf15.tar.gz   1 x86-64-sse41-popcnt
mk sf14  sf14.tar.gz   1 x86-64-sse41-popcnt
mk sf13  sf13.tar.gz   1 x86-64-sse41-popcnt
mk sf12  sf12.tar.gz   1 x86-64-modern
mk sf11  sf11.tar.gz   1 x86-64-modern
mkdir -p /opt/fc && tar xzf $I/fastchess.tar.gz -C /opt/fc --strip-components=1
cd /opt/fc && make -j4 NATIVE=-march=x86-64 GIT_SHA=7fe3497e GIT_DATE=01010101 > $L/fc.txt 2>&1 || (tail -40 $L/fc.txt; exit 1)
cp fastchess $B/fastchess
sha256sum $B/* $I/*
