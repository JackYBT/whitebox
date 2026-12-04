#!/usr/bin/env python3
"""Replay a small, colour-paired WhiteBox vs T3254 clock match."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import chess
import chess.pgn

from build import build, limits


def match(build_dir: Path, output: Path, pairs: int, tc: str, offset: int = 0, variant: str = "WhiteBox", opponent: str = "t3254") -> dict:
    limits()
    output.mkdir(parents=True, exist_ok=False)
    book = ROOT / ("evidence/compact/books/C1.txt" if variant == "WhiteBox" else "evidence/mechanistic/books/confirm.txt")
    fens = book.read_text().splitlines()[offset:offset + pairs]
    if len(fens) != pairs:
        raise ValueError("Book slice is too short")
    epd = output / "openings.epd"
    epd.write_text("\n".join(chess.Board(fen).epd(hmvc=chess.Board(fen).halfmove_clock, fmvn=chess.Board(fen).fullmove_number) for fen in fens) + "\n")
    binary_dir = build_dir.resolve() / "bin"
    cmd = [str(binary_dir / "fastchess"), "-engine", "cmd=" + str(binary_dir / variant), "name=A", "-engine", "cmd=" + str(binary_dir / opponent), "name=B", "-each", "tc=" + tc, "option.Threads=1", "option.Hash=16", "option.Use NNUE=false", "-rounds", str(pairs), "-games", "2", "-concurrency", "1", "-openings", "file=" + str(epd.resolve()), "format=epd", "order=sequential", "-pgnout", "file=" + str((output / "games.pgn").resolve()), "-autosaveinterval", "0", "-srand", "16"]
    with (output / "runner.log").open("w") as stream:
        subprocess.run(cmd, cwd=output, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=max(180, pairs * 2 * (float(tc.split("+")[0]) * 5 + 60)))
    counts = {"W": 0, "D": 0, "L": 0}
    rows = []
    plies = 0
    with (output / "games.pgn").open() as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            if game.errors:
                raise ValueError("PGN parsing failed")
            board = game.board()
            start = board.fen()
            ply = 0
            for move in game.mainline_moves():
                if move not in board.legal_moves:
                    raise ValueError("Illegal move")
                board.push(move)
                plies += 1
                ply += 1
            if game.headers["TimeControl"] != tc:
                raise ValueError("Time control mismatch")
            result = game.headers["Result"]
            if result not in ("1-0", "0-1", "1/2-1/2"):
                raise ValueError("Unfinished game")
            score = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[result]
            if game.headers["White"] != "A":
                score = 1 - score
            counts["W" if score == 1 else "L" if score == 0 else "D"] += 1
            rows.append({"fen": start, "white": game.headers["White"], "result": result, "plies": ply, "termination": game.headers.get("Termination", "")})
    if len(rows) != pairs * 2:
        raise ValueError("Incorrect game count")
    for fen in fens:
        seats = sorted(row["white"] for row in rows if row["fen"] == fen)
        if seats != ["A", "B"]:
            raise ValueError("Colour pairing failed")
    result = {"purpose": "small-scale reproduction of the WhiteBox clock experiment; not an Elo confirmation", "a": variant, "b": opponent, "tc": tc, "threads_per_engine": 1, "hash_mib": 16, "nnue": False, "pairs": pairs, "games": pairs * 2, "plies_validated": plies, "illegal_moves": 0, **counts, "opening_offset": offset, "sha_a": hashlib.sha256((binary_dir / variant).read_bytes()).hexdigest(), "sha_b": hashlib.sha256((binary_dir / opponent).read_bytes()).hexdigest(), "pgn_sha256": hashlib.sha256((output / "games.pgn").read_bytes()).hexdigest(), "results": rows}
    (output / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="WhiteBox")
    parser.add_argument("--opponent", default="t3254")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--tc", default="10+0.1")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, default=ROOT / "replay")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("pairs must be positive")
    if not args.skip_build:
        build(list(dict.fromkeys([args.opponent, args.variant])), args.build_dir)
    match(args.build_dir, args.output.resolve(), args.pairs, args.tc, args.offset, args.variant, args.opponent)


if __name__ == "__main__":
    main()
