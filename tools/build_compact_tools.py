#!/usr/bin/env python3
"""Build the compact fitter and three original feature extractors using bundled T3254 objects."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import shlex
import subprocess
from pathlib import Path
from build import ROOT, limits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
    parser.add_argument('--out', type=Path, default=ROOT / 'build-compact-tools')
    args = parser.parse_args()
    limits()
    base = args.build_dir.resolve() / 'src/t3254/src'
    objects = sorted(p for p in base.rglob('*.o') if p.name not in ('main.o', 'evaluate.o'))
    if len(objects) < 20:
        raise ValueError('Build T3254 first; its complete objects are required')
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise RuntimeError('A C++17 compiler is required')
    source = ROOT / 'fitting/compact/tools'
    # Inline attack indexing and LLVM objects must use exactly the engine's
    # architecture definitions and link-time optimization mode.
    log = args.build_dir.resolve() / 'logs/t3254.log'
    command = next(line for line in log.read_text().splitlines() if ' -c ' in line)
    tokens = shlex.split(command)
    flags = [token for token in tokens[1:tokens.index('-c')]
             if token != '-fexperimental-new-pass-manager']
    if not any(token.startswith('-DIS_64BIT') for token in flags):
        raise ValueError('Only a consistently configured 64-bit engine build is supported')
    flags.extend(['-pthread', '-I' + str(base), '-I' + str(source)])
    hook = output / 'eval_terms_hook.o'
    subprocess.run([compiler, *flags, '-c', str(source / 'eval_terms_hook.cpp'), '-o', str(hook)], check=True)
    for name, filename in [('extract_v2', 'extract_mech_v2.cpp'), ('extract_v3', 'extract_v3_zeronps.cpp'), ('extract_v4', 'extract_v4_extra.cpp')]:
        subprocess.run([compiler, *flags, str(source / filename), *map(str, objects), str(hook), '-o', str(output / name)], check=True)
    subprocess.run([compiler, *flags, str(source / 'fit_mech_v4.cpp'), '-o', str(output / 'fit_compact')], check=True)
    result = {'pass': True, 'scope': 'original compact fitter and CSR feature extractors',
              'binaries': {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ['extract_v2', 'extract_v3', 'extract_v4', 'fit_compact']}}
    (output / 'BUILD.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
