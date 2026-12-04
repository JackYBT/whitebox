#!/usr/bin/env python3
"""Recreate first-order zone-discovery responses from an inspector weight dump and mean Jacobian."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--jacobian', type=Path, default=Path(__file__).resolve().parents[1] / 'fitting/mechanistic/discovery/mean-jacobian.f64')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    discovery = Path(__file__).resolve().parents[1] / 'fitting/mechanistic/discovery'
    inputs = json.loads((discovery / 'INPUTS.json').read_text())
    for row in inputs['inputs']:
        if row['file'] == 'devfit_J_quiet.f64':
            continue
        data = (args.weights / row['file']).read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Weight dump hash mismatch: ' + row['file'])
    psqt = np.fromfile(args.weights / 'psqt_halfka.i32', dtype='<i4').reshape(32, 11, 64, 8).astype(np.float64) / 32.0
    ft = np.fromfile(args.weights / 'ft_weights.i16', dtype='<i2').reshape(32 * 11 * 64, 1024).astype(np.float32)
    jac = np.fromfile(args.jacobian, dtype='<f8').reshape(8, 2, 1024)
    effective = psqt + (ft @ (0.5 * (jac[:, 0] - jac[:, 1])).astype(np.float32).T).reshape(32, 11, 64, 8).astype(np.float64)
    reference = np.fromfile(discovery / 'effective.f64', dtype='<f8').reshape(effective.shape)
    # Float32 matrix products may use different reduction orders across BLAS implementations.
    if not np.allclose(effective, reference, rtol=1e-5, atol=1e-4):
        raise ValueError('First-order responses differ outside the stated numerical tolerance')
    with args.output.open('xb') as stream:
        stream.write(effective.astype('<f8').tobytes())
    print(json.dumps({'pass': True, 'max_abs_error': float(np.max(np.abs(effective - reference))),
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
