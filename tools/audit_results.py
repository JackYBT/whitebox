#!/usr/bin/env python3
"""Recompute archived Elo from colour-paired outcomes; optionally replay every claimed PGN."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import chess.pgn

CLAIMS = {"compact": ["C1", "C2", "C3", "C4"], "mechanistic": [
    "CONF10_w5_dl01s80", "CONF60_w5_dl01s80",
    "SF16_10_w5_dl01s80", "SF16_60_w5_dl01s80",
    "ATTR_L1_geo16", "ATTR_L2_gem12", "ATTR_L3_net16", "ATTR_L4_net_vs_geo",
]}


def elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return 400 * math.log10(score / (1 - score))


def summary(folder: Path, replay: bool = False) -> dict:
    paired: dict[tuple[str, str], list[float]] = {}
    counter = collections.Counter()
    expected = collections.Counter()
    shas_a, shas_b, tcs, engines = set(), set(), set(), set()
    time_losses = 0
    for line in (folder / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("rc", 0) != 0:
            raise ValueError("A claimed match has a failed shard: " + folder.name)
        shas_a.add(row["sha_a"])
        shas_b.add(row["sha_b"])
        tcs.add(row["tc"])
        engines.add((row["a"], row["b"]))
        for game in row["games"]:
            value = {"1-0": 1., "0-1": 0., "1/2-1/2": 0.5}[game["result"]]
            if game["white"] != "A":
                value = 1 - value
            counter["W" if value == 1 else "L" if value == 0 else "D"] += 1
            paired.setdefault((row["id"], game["fen"]), []).append(value)
            expected[(game["fen"], game["white"], game["result"])] += 1
            if "plies" in game:
                expected[("plies", game["fen"], game["white"], game["result"], int(game["plies"]))] += 1
            time_losses += "time" in game["term"].lower()
    if len(shas_a) != 1 or len(shas_b) != 1 or len(tcs) != 1 or len(engines) != 1:
        raise ValueError("Claim contains inconsistent binaries, clocks, or competitors")
    if any(len(values) != 2 for values in paired.values()):
        raise ValueError("Incomplete opening pair")
    means = [sum(values) / 2 for values in paired.values()]
    n = sum(counter.values())
    score = (counter["W"] + 0.5 * counter["D"]) / n
    variance = sum((x - score) ** 2 for x in means) / (len(means) - 1)
    se = math.sqrt(variance / len(means))
    result = {"tag": folder.name, "a": next(iter(engines))[0], "b": next(iter(engines))[1], "games": n, **dict(counter), "pairs": len(means), "time_control": next(iter(tcs)), "score": score, "elo": elo(score), "lo": elo(score - 1.96 * se), "hi": elo(score + 1.96 * se), "time_forfeits": time_losses, "sha_a": next(iter(shas_a)), "sha_b": next(iter(shas_b))}
    # Every claim's exact starting positions are also an explicit release opening book.
    book = folder / "openings.fens"
    positions = list(dict.fromkeys(key[1] for key in paired))
    if book.exists():
        if book.read_text().splitlines() != positions:
            raise ValueError("Claim opening book mismatch")
    else:
        book.write_text("\n".join(positions) + "\n")
    result["opening_sha256"] = hashlib.sha256(book.read_bytes()).hexdigest()
    if replay:
        observed = collections.Counter()
        has_plies = any(key[0] == "plies" for key in expected)
        plies = 0
        archives = sorted(folder.glob("*.pgn.gz"))
        if not archives:
            raise ValueError("No PGN archives")
        for archive in archives:
            with gzip.open(archive, "rt") as stream:
                while (game := chess.pgn.read_game(stream)) is not None:
                    if game.errors:
                        raise ValueError("PGN parse error")
                    board = game.board()
                    fen = board.fen()
                    count = 0
                    for move in game.mainline_moves():
                        if move not in board.legal_moves:
                            raise ValueError("Illegal move")
                        board.push(move)
                        count += 1
                    if game.headers.get("TimeControl") != next(iter(tcs)):
                        raise ValueError("PGN clock mismatch")
                    observed[(fen, game.headers["White"], game.headers["Result"])] += 1
                    key = ("plies", fen, game.headers["White"], game.headers["Result"], count)
                    if has_plies:
                        observed[key] += 1
                    plies += count
        if observed != expected:
            raise ValueError("PGN and result JSON disagree: " + folder.name)
        result.update({"pgn_games_verified": n, "legal_plies_verified": plies, "illegal_moves": 0})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--component", choices=sorted(CLAIMS))
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/CLAIMS.json")
    args = parser.parse_args()
    results = []
    for component, tags in CLAIMS.items():
        if args.component and component != args.component:
            continue
        for tag in tags:
            folder = ROOT / "evidence" / component / "games" / tag
            if not folder.exists():
                raise FileNotFoundError("Required confirmed match: " + component + "/" + tag)
            row = summary(folder, args.replay)
            row["component"] = component
            results.append(row)
            print(component, tag, row["games"], round(row["elo"], 3), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
