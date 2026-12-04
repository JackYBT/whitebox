#!/usr/bin/env python3
"""Reconstruct the compact WhiteBox header and every source file from its frozen fit."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from build import ROOT, materialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'build-compact-check')
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    module_path = ROOT / 'fitting/compact/tools/gen_mech_v4_patch.py'
    spec = importlib.util.spec_from_file_location('compact_generator', module_path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    fit_path = ROOT / 'fitting/compact/fits/W4_10_CW_PH6_ZMOB.json'
    fit = json.loads(fit_path.read_text())
    header = generator.gen_header(fit).encode()
    expected = (ROOT / 'tables/WhiteBox/mech_v2.h').read_bytes()
    if header != expected or fit['n_vals'] != 6902 or fit['nnz_vals'] != 6269:
        raise ValueError('Compact header reconstruction differs')
    if set(map(int, fit['blocks'])) & {5, 6, 12, 13, 18}:
        raise ValueError('Compact candidate unexpectedly contains king-zone blocks')
    materialize('t3254', output / 'base', brand=False)
    generator.T3254_DIR = output / 'base'
    generator.patch_tree(fit, output / 'generated')
    materialize('WhiteBox', output / 'submitted', brand=False)
    files = [p for p in (output / 'submitted/src').rglob('*') if p.is_file()]
    for p in files:
        relative = p.relative_to(output / 'submitted')
        if p.read_bytes() != (output / 'generated' / relative).read_bytes():
            raise ValueError('Compact source reconstruction differs: ' + str(relative))
    result = {'pass': True, 'variant': 'WhiteBox', 'historical_candidate': fit['name'],
              'stored_values': 6902, 'nonzero_values': 6269, 'source_files_equal': len(files),
              'header_sha256': hashlib.sha256(expected).hexdigest(),
              'fit_sha256': hashlib.sha256(fit_path.read_bytes()).hexdigest(),
              'king_zone_fitted_blocks': False}
    (output / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
