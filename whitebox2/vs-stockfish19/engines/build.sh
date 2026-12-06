set -e
cd /opt
mkdir -p f bin logs
tar xzf inputs/stock.tar.gz -C f
cd f && patch --batch --forward -p1 < /opt/inputs/FINAL.diff > /opt/logs/patch.txt
chmod 755 /opt/inputs/clang-compat
cd src && make -j4 all ARCH=x86-64-sse41-popcnt COMP=clang optimize=yes debug=no lto=no CXX=/opt/inputs/clang-compat \
  "EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF -msse4.1 -mpopcnt -fno-fast-math" > /opt/logs/f.txt 2>&1 || (tail -40 /opt/logs/f.txt; exit 1)
cp stockfish /opt/bin/F
mkdir -p /opt/s19 && tar xzf /opt/inputs/sf19-source.tar.gz -C /opt/s19 --strip-components=1
cp /opt/inputs/nn-1a298aa575a0.nnue /opt/s19/src/
cd /opt/s19/src && make -j4 build ARCH=x86-64-avx2 COMP=clang > /opt/logs/s19.txt 2>&1 || (tail -40 /opt/logs/s19.txt; exit 1)
cp stockfish /opt/bin/S19
mkdir -p /opt/fc && tar xzf /opt/inputs/fastchess.tar.gz -C /opt/fc --strip-components=1
cd /opt/fc && make -j4 NATIVE=-march=x86-64 GIT_SHA=7fe3497e GIT_DATE=01010101 > /opt/logs/fc.txt 2>&1 || (tail -40 /opt/logs/fc.txt; exit 1)
cp fastchess /opt/bin/fastchess
sha256sum /opt/bin/* /opt/inputs/*
