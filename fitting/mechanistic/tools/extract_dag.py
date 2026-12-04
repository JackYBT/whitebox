"""DAgger positions: sample quiet-ish positions from this run's own screen games (my king-zone engines vs T3254).
Writes dag/<name>.fens and dag/<name>_meta.tsv (same columns as corpus_v7 meta; is_val by game hash, 15%)."""
import gzip, hashlib, random, sys
from pathlib import Path
import chess, chess.pgn
name, per_game = sys.argv[1], int(sys.argv[2])
tags = sys.argv[3:]
rng = random.Random(77)
fens, meta = [], []
seen = set()
for tag in tags:
    for f in sorted(Path("games", tag).glob("*.pgn.gz")):
        with gzip.open(f, "rt") as h:
            while True:
                g = chess.pgn.read_game(h)
                if g is None:
                    break
                b = g.board()
                res = {"1-0": 1.0, "0-1": 0.0}.get(g.headers.get("Result"), 0.5)
                gh = int(hashlib.md5((str(f) + g.headers.get("Round", "") + g.headers.get("FEN", "")).encode()).hexdigest()[:8], 16)
                cands = []
                for i, mv in enumerate(g.mainline_moves()):
                    b.push(mv)
                    if i >= 8 and not b.is_check() and not b.is_game_over():
                        cands.append(b.fen())
                for fen in rng.sample(cands, min(per_game, len(cands))):
                    k = " ".join(fen.split()[:2])
                    if k in seen:
                        continue
                    seen.add(k)
                    bd = chess.Board(fen)
                    u = len(bd.pieces(chess.KNIGHT, 1) | bd.pieces(chess.KNIGHT, 0)) + len(bd.pieces(chess.BISHOP, 1) | bd.pieces(chess.BISHOP, 0)) \
                        + 2 * len(bd.pieces(chess.ROOK, 1) | bd.pieces(chess.ROOK, 0)) + 4 * len(bd.pieces(chess.QUEEN, 1) | bd.pieces(chess.QUEEN, 0))
                    q = len(bd.pieces(chess.QUEEN, 1) | bd.pieces(chess.QUEEN, 0))
                    fens.append(fen)
                    meta.append(f"{len(meta)}\t{gh}\t{1 if gh % 100 < 15 else 0}\t{res}\t{bd.ply()}\t1\t{u}\t{q}")
Path(f"dag/{name}.fens").write_text("\n".join(fens) + "\n")
Path(f"dag/{name}_meta.tsv").write_text("idx\tgame_hash\tis_val\tresult_w\tply\tsuper_quiet\tu\tqueens\n" + "\n".join(meta) + "\n")
print(name, len(fens))
