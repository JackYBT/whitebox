#!/usr/bin/env python3
"""Regenerate the shipped w10 tables with the original generator, offline.

The tiny vector adapter covers only the generator's one-dimensional arithmetic.
Full research scripts can instead use NumPy; no dependency is needed for this check.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Vector(list):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        return Vector(result) if isinstance(index, slice) else result

    def copy(self):
        return Vector(self)

    def astype(self, dtype):
        return Vector(dtype(value) for value in self)

    def __add__(self, other):
        if isinstance(other, (list, tuple)):
            assert len(self) == len(other)
            return Vector(a + b for a, b in zip(self, other))
        return Vector(a + other for a in self)

    def __iadd__(self, other):
        self[:] = self + other
        return self

    def __mul__(self, scale):
        return Vector(value * scale for value in self)


def load(name: str):
    path = ROOT / "fitting/gemini" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    adapter = types.ModuleType("numpy")
    adapter.ndarray = Vector
    adapter.float32 = float
    adapter.float64 = float
    adapter.int32 = int
    adapter.zeros = lambda n, dtype=float: Vector(dtype(0) for _ in range(n))
    adapter.frombuffer = lambda raw, dtype=float, offset=0: Vector(value[0] for value in struct.iter_unpack("<f", raw[offset:]))
    adapter.rint = lambda values: Vector(round(value) for value in values)
    adapter.mean = lambda values: sum(values) / len(values)
    sys.modules["numpy"] = adapter
    load("build_w9_trees")
    generator = load("build_w10_trees")
    weights = args.weights or (ROOT / "fitting/gemini/analysis/w10_weights/w10_ppfull_ph4bc_u50.bin")
    mask, families = generator.load_and_fold_weights(weights, 0.82)
    header, meta = generator.build_header("w10_ppfull_ph4bc_82", mask, families, 0.82, False)
    if args.output:
        args.output.write_text(header)
    if args.weights:
        print(json.dumps({"scores": meta["total_scores"], "sha256": hashlib.sha256(header.encode()).hexdigest(), "scope": "new refit header; no strength claim"}, indent=2))
        return
    expected = (ROOT / "tables/w10/sf19_tables.h").read_bytes()
    if header.encode() != expected:
        raise ValueError("Regenerated w10 header does not match")
    if expected != (ROOT / "tables/F/sf19_tables.h").read_bytes():
        raise ValueError("F does not contain the same w10 tables")
    print(json.dumps({"check": "w10 and F table regeneration", "scores": meta["total_scores"], "sha256": hashlib.sha256(expected).hexdigest(), "pass": True}, indent=2))


if __name__ == "__main__":
    main()
