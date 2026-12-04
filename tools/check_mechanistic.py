#!/usr/bin/env python3
"""Reconstruct the secondary net-zone engine's exact deployed header and complete source from the stored fit."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from build import ROOT, materialize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'build-mechanistic-check')
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = ROOT / 'fitting/mechanistic/tools/mkengine.py'
    spec = importlib.util.spec_from_file_location('mech_generator', path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    fit = ROOT / 'fitting/mechanistic/fits/kz16_l0.1_g7_dag1.txt'
    zone = ROOT / 'fitting/mechanistic/fits/zmap_k16.txt'
    meta, mg, eg, count = generator.read_fit(fit)
    header, values = generator.header(meta, mg, eg, count, zone.read_text().split(), 0.8, 0.8)
    expected = (ROOT / 'tables/NetZones/mechkz.h').read_bytes()
    if header.encode() != expected or values != 29801:
        raise ValueError('Stored fit does not reconstruct the WhiteBox header')
    generator.HERE = output
    materialize('t3254', output / 'trees/base', brand=False)
    generated = generator.build_tree('generated', 'base', header, True, False)
    materialize('WhiteBox-NetZones', output / 'submitted', brand=False)
    source = output / 'submitted/src'
    files = [p for p in source.rglob('*') if p.is_file()]
    for p in files:
        if p.read_bytes() != (generated / 'src' / p.relative_to(source)).read_bytes():
            raise ValueError('Source reconstruction differs: ' + str(p.relative_to(source)))
    result = {'pass': True, 'variant': 'WhiteBox-NetZones', 'fitted_nonzero_values': values,
              'source_files_equal': len(files), 'scale': 0.8, 'minimum_cell_count': 30,
              'header_sha256': hashlib.sha256(expected).hexdigest(),
              'fit_sha256': hashlib.sha256(fit.read_bytes()).hexdigest(),
              'zone_map_sha256': hashlib.sha256(zone.read_bytes()).hexdigest()}
    (output / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
