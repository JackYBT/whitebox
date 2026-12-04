#!/usr/bin/env python3
"""Build the original SF19 inspector against a pinned, separately fetched official source tree."""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import hashlib
import shutil
import subprocess
from pathlib import Path
from build import ROOT, limits

SOURCES = ['attacks.cpp', 'benchmark.cpp', 'bitboard.cpp', 'engine.cpp', 'evaluate.cpp', 'memory.cpp',
           'misc.cpp', 'movegen.cpp', 'movepick.cpp', 'position.cpp', 'score.cpp', 'search.cpp',
           'thread.cpp', 'timeman.cpp', 'tt.cpp', 'tune.cpp', 'uci.cpp', 'ucioption.cpp',
           'syzygy/tbprobe.cpp', 'nnue/network.cpp', 'nnue/nnue_accumulator.cpp',
           'nnue/nnue_misc.cpp', 'nnue/features/half_ka_v2_hm.cpp']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path, default=ROOT / 'analysis/stockfish19/src', help='the src directory of the pinned official SF19 checkout')
    parser.add_argument('--out', type=Path, default=ROOT / 'build-inspector')
    args = parser.parse_args()
    limits()
    source = args.source.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise RuntimeError('A C++20 compiler is required')
    flags = ['-O3', '-DNDEBUG', '-std=c++20', '-DNNUE_EMBEDDING_OFF', '-I' + str(source)]
    def compile_one(name: str) -> str:
        target = output / (name.replace('/', '_') + '.o')
        subprocess.run([compiler, *flags, '-c', str(source / name), '-o', str(target)], check=True)
        return str(target)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_one, SOURCES))
    subprocess.run([compiler, *flags, str(ROOT / 'fitting/mechanistic/tools/mech_inspector.cpp'),
                    *objects, '-pthread', '-o', str(output / 'mech_inspector')], check=True)
    result = {'pass': True, 'upstream_commit': 'edb0d9db6731067ec50ce619ff372b463bc4dd5d',
              'binary_sha256': hashlib.sha256((output / 'mech_inspector').read_bytes()).hexdigest(),
              'scope': 'optional analysis tool; not linked into WhiteBox'}
    (output / 'BUILD.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
