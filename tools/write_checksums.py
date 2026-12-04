#!/usr/bin/env python3
"""Regenerate the source release manifest after an intentional edit."""
from __future__ import annotations
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    lines = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in (".git", ".venv", "__pycache__") for part in rel.parts) or path.suffix == ".pyc":
            continue
        if len(rel.parts) > 1 and rel.parts[0].startswith(("build", "replay")):
            continue
        if len(rel.parts) > 1 and rel.parts[:2] == ("data", "unpacked"):
            continue
        if rel == Path("CHECKSUMS.sha256"):
            continue
        lines.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(rel))
    (ROOT / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")
    print("Wrote", len(lines), "SHA-256 checksums")


if __name__ == "__main__":
    main()
