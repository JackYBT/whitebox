#!/usr/bin/env python3
"""Check opposite-colour pairing and book coverage for every confirmed experiment."""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    claims = json.loads((ROOT / "evidence/CLAIMS.json").read_text())
    results = []
    for claim in claims:
        component, tag = claim["component"], claim["tag"]
        root = ROOT / "evidence" / component
        pairs: dict = collections.defaultdict(list)
        for line in (root / "games" / tag / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            for game in row["games"]:
                pairs[(row["id"], game["fen"])].append(game["white"])
        if any(sorted(seats) != ["A", "B"] for seats in pairs.values()):
            raise ValueError("Opening pair lacks opposite colours: " + tag)
        positions = {fen for _, fen in pairs}
        matches = []
        for book in sorted((root / "books").glob("*.txt")):
            if positions <= set(book.read_text().splitlines()):
                matches.append({"book": str(book.relative_to(ROOT)), "sha256": hashlib.sha256(book.read_bytes()).hexdigest()})
        if not matches:
            raise ValueError("No included source book covers the claim: " + component + "/" + tag)
        results.append({"component": component, "tag": tag, "pairs": len(pairs), "distinct_positions": len(positions), "covering_source_books": matches})
    output = ROOT / "verification/openings.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"pass": True, "claims": results}, indent=2) + "\n")
    print("Verified opposite-colour pairs and included source books for", len(results), "confirmations")


if __name__ == "__main__":
    main()
