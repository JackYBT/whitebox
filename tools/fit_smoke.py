#!/usr/bin/env python3
"""Exercise the original mechanistic fitter on 1,024 fixed corpus rows."""
from __future__ import annotations
import argparse
import json
import math
import subprocess
from pathlib import Path
from build import ROOT, limits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
    parser.add_argument('--output', type=Path, default=ROOT / 'build-fit-smoke')
    args = parser.parse_args()
    limits()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fit = output / 'fit.txt'
    command = [str(args.build_dir.resolve() / 'bin/fitkz'), str(ROOT / 'data/smoke/corpus'),
               str(ROOT / 'fitting/mechanistic/fits/zmap_k16.txt'), str(fit), '0.1', '2', '7', '1024']
    with (output / 'fit.log').open('w') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    lines = fit.read_text().splitlines()
    if not lines[0].startswith('D 22724 NZ 16 groups 7 ') or len(lines) != 22725:
        raise ValueError('Unexpected fit dimensions')
    if any(not math.isfinite(float(v)) for line in lines[1:] for v in line.split()[1:]):
        raise ValueError('Non-finite fit output')
    result = {'pass': True, 'input_rows': 1024, 'epochs': 2, 'dimensions_per_phase': 22724,
              'scope': 'original fitting pipeline smoke; not final coefficients or a strength claim'}
    (output / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
