#!/usr/bin/env python3
"""Generate balanced 16-ply openings with the original single-seed recipe."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from build import ROOT, limits
sys.path.insert(0, str(ROOT / "vendor"))
ENGINE = ROOT / "build/bin/sf16"

def _gen_one_seed(args: tuple[int, int]) -> list[str]:
    import random
    import chess
    import chess.engine
    seed, count = args
    rng = random.Random(seed)
    eng = chess.engine.SimpleEngine.popen_uci(str(ENGINE))
    eng.configure({"Threads": 1, "Hash": 16, "Use NNUE": False})
    seen, out = set(), []
    try:
        while len(out) < count:
            board = chess.Board()
            eng.protocol.send_line("ucinewgame")
            ok = True
            for _ in range(16):
                infos = eng.analyse(board, chess.engine.Limit(nodes=4000), multipv=4)
                scored = [(i["score"].relative.score(mate_score=100000), i["pv"][0]) for i in infos if i.get("pv")]
                if not scored:
                    ok = False
                    break
                best = max(s for s, _ in scored)
                board.push(rng.choice([m for s, m in scored if s >= best - 50]))
                if board.is_game_over():
                    ok = False
                    break
            if not ok:
                continue
            key = " ".join(board.fen().split()[:4])
            if key in seen:
                continue
            info = eng.analyse(board, chess.engine.Limit(nodes=40000))
            if abs(info["score"].white().score(mate_score=100000)) > 50:
                continue
            seen.add(key)
            out.append(board.fen())
    finally:
        eng.quit()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    limits()
    ENGINE = args.engine.resolve()
    fens = _gen_one_seed((args.seed, args.count))
    with args.output.open("x") as stream:
        stream.write("\n".join(fens) + "\n")
