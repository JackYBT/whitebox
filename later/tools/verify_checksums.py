#!/usr/bin/env python3
"""Verify every file listed in the release SHA-256 manifest."""
from __future__ import annotations
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    count = 0
    for line in (ROOT / "CHECKSUMS.sha256").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        if Path(rel).is_absolute() or ".." in Path(rel).parts or ROOT not in path.resolve().parents:
            raise ValueError("Invalid manifest path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Checksum mismatch: " + rel)
        count += 1
    print("Verified", count, "SHA-256 checksums")


if __name__ == "__main__":
    main()
