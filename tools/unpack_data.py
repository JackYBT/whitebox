#!/usr/bin/env python3
"""Expand the bundled fitting inputs; verify each raw payload against provenance."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def unpack(output: Path) -> None:
    rows = json.loads((ROOT / "docs/INPUT-PROVENANCE.json").read_text())
    for row in rows:
        if "raw_sha256" not in row:
            continue
        rel = row["path"]
        assert rel.startswith("data/") and rel.endswith(".gz")
        target = output / rel[5:-3]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with gzip.open(ROOT / rel, "rb") as source, target.open("wb") as sink:
            while block := source.read(1024 * 1024):
                digest.update(block)
                sink.write(block)
        if digest.hexdigest() != row["raw_sha256"]:
            raise ValueError("Raw input checksum failed: " + rel)
        print("Verified", str(target.relative_to(output)), flush=True)
    # Both pair fits use the identical v7 FENs, metadata and official SF19 labels.
    for suffix in (".fens", "_meta.tsv", "_sf19.bin"):
        source = output / "gemini" / ("corpus_v7" + suffix)
        target = output / "pairs" / ("v7" + suffix)
        target.write_bytes(source.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/unpacked")
    unpack(parser.parse_args().output.resolve())
