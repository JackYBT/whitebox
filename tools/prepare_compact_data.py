#!/usr/bin/env python3
"""Regenerate compact CSR fitting features from bundled positions, or run a fixed-row fitter smoke."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from build import ROOT, limits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tools', type=Path, default=ROOT / 'build-compact-tools')
    parser.add_argument('--output', type=Path, default=ROOT / 'build-compact-data')
    parser.add_argument('--fens', type=Path, default=ROOT / 'data/unpacked/gemini/corpus_v7.fens')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--check-archived-hashes', action='store_true')
    args = parser.parse_args()
    limits()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fens = ROOT / 'data/smoke/corpus.fens' if args.smoke else args.fens.resolve()
    tools = args.tools.resolve()
    for binary, prefix in [('extract_v2', 'v7v2'), ('extract_v3', 'v7v3_extra'), ('extract_v4', 'v7v4_extra')]:
        with (output / (binary + '.log')).open('w') as stream:
            subprocess.run([str(tools / binary), str(fens), str(output / prefix), '4'], stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = len(fens.read_text().splitlines())
    if (output / 'v7v2_base.f32').stat().st_size != rows * 6 * 4:
        raise ValueError('Feature row count differs')
    archived = json.loads((ROOT / 'fitting/compact/GENERATED-DATA.json').read_text())
    generated = {row['file']: hashlib.sha256((output / row['file']).read_bytes()).hexdigest() for row in archived}
    if args.check_archived_hashes:
        if args.smoke:
            parser.error('archived hashes cover the full dataset')
        for row in archived:
            if generated[row['file']] != row['sha256']:
                raise ValueError('Generated CSR differs from archived original: ' + row['file'])
    if args.smoke:
        corpus = output / 'corpus'
        corpus.mkdir()
        for old, new in [('corpus_sf19.bin', 'corpus_v7_sf19.bin'), ('corpus_meta.tsv', 'corpus_v7_meta.tsv')]:
            shutil.copy2(ROOT / 'data/smoke' / old, corpus / new)
        original = (ROOT / 'fitting/compact/analysis/wave4_specs.tsv').read_text().splitlines()
        selected = [line.split('\t') for line in original if line.startswith('W4_10_CW_PH6_ZMOB\t')]
        if len(selected) != 1:
            raise ValueError('Compact fit recipe is missing or ambiguous')
        spec = selected[0]
        spec[6] = str(output / 'refit.json')
        (output / 'specs.tsv').write_text('\t'.join(spec) + '\n')
        with (output / 'fit.log').open('w') as stream:
            subprocess.run([str(tools / 'fit_compact'), str(output / 'v7v2'), str(output / 'v7v3_extra'), str(output / 'v7v4_extra'), str(corpus), str(output / 'specs.tsv')], stdout=stream, stderr=subprocess.STDOUT, check=True)
        fit = json.loads((output / 'refit.json').read_text())
        if fit['n_vals'] != 6902:
            raise ValueError('Unexpected compact fit dimensions')
    result = {'pass': True, 'rows': rows, 'smoke_refit': args.smoke, 'generated_sha256': generated,
              'archived_hashes_checked': args.check_archived_hashes,
              'scope': 'fitting pipeline check; a new fit has no strength claim'}
    (output / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
