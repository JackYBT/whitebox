"""Extract 150,000 quiet DAgger Round-3 positions from Wave 2's top 6 winning matches.
Appends strictly to training split (is_val=0) so the 20k held-out SF19 d9 val benchmark stays 100% identical!
"""
from __future__ import annotations

import gzip
import hashlib
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
W2_DIRS = [
    BASE / "games" / "W2_simd4z_dagbox80",
    BASE / "games" / "W2_simd4z_core",
    BASE / "games" / "W2_simd4z_dag80",
    BASE / "games" / "W2_simd4z_sup65",
    BASE / "games" / "W2_simd3z_all",
    BASE / "games" / "W2_simd4z_only",
]
RE_HDR = re.compile(r'^\[(\w+) "([^"]*)"\]', re.M)
RE_COMMENT = re.compile(r'\{[^}]*\}')
RE_MOVENUM = re.compile(r'\d+\.+')


def parse_file(args):
    fpath, max_per_game, seed = args
    rng = random.Random(seed)
    try:
        raw = gzip.open(fpath, "rt", errors="replace").read()
    except Exception:
        return []
    out = []
    for g_idx, chunk in enumerate(raw.split("[Event ")[1:]):
        hdrs = dict(RE_HDR.findall(chunk))
        res_s = hdrs.get("Result", "")
        res_w = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(res_s)
        if res_w is None:
            continue
        fen0 = hdrs.get("FEN")
        if not fen0:
            continue
        parts = chunk.split("\n\n", 1)
        if len(parts) < 2:
            continue
        body = RE_MOVENUM.sub(" ", RE_COMMENT.sub(" ", parts[1]))
        try:
            board = chess.Board(fen0)
        except Exception:
            continue
        ghash = int(hashlib.blake2b(f"w2:{fpath}:{g_idx}".encode(), digest_size=4).hexdigest(), 16)
        cands = []
        prev_quiet = False
        ply = 0
        for tok in body.split():
            if tok in ("1-0", "0-1", "1/2-1/2", "*"):
                break
            try:
                mv = board.parse_san(tok)
            except Exception:
                break
            cur_quiet = (not board.is_check()) and (not board.is_capture(mv)) and (mv.promotion is None)
            if ply >= 2 and cur_quiet and bin(board.occupied).count("1") >= 5:
                u = (
                    len(board.pieces(chess.KNIGHT, chess.WHITE)) + len(board.pieces(chess.KNIGHT, chess.BLACK))
                    + len(board.pieces(chess.BISHOP, chess.WHITE)) + len(board.pieces(chess.BISHOP, chess.BLACK))
                    + 2 * (len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK)))
                    + 4 * (len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK)))
                )
                q = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
                cands.append((board.fen(), ghash, res_w, ply, 1 if prev_quiet else 0, min(u, 24), q))
            board.push(mv)
            prev_quiet = cur_quiet
            ply += 1
        if not cands:
            continue
        if len(cands) > max_per_game:
            step = len(cands) / max_per_game
            chosen = []
            for k in range(max_per_game):
                lo = int(k * step)
                hi = max(lo + 1, int((k + 1) * step))
                sub = cands[lo:hi]
                sq = [c for c in sub if c[4] == 1]
                chosen.append(rng.choice(sq if sq else sub))
            cands = chosen
        out.extend(cands)
    return out


def main() -> None:
    files = []
    for d in W2_DIRS:
        files.extend(sorted(str(p) for p in d.glob("*.pgn.gz")))
    print(f"Found {len(files)} Wave 2 pgn.gz files", flush=True)
    tasks = [(f, 15, 70000 + i) for i, f in enumerate(files)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(parse_file, tasks, chunksize=4):
            rows.extend(part)
    # Deduplicate against existing corpus_v2.fens!
    existing = set(" ".join(l.split()[:4]) for l in (HERE / "corpus_v2.fens").read_text().splitlines())
    rng = random.Random(2026120399)
    rng.shuffle(rows)
    uniq = []
    for r in rows:
        k = " ".join(r[0].split()[:4])
        if k in existing:
            continue
        existing.add(k)
        uniq.append(r)
        if len(uniq) >= 150000:
            break
    print(f"Extracted {len(uniq)} brand-new unique quiet DAgger Round-3 positions!", flush=True)
    (HERE / "dagger2.fens").write_text("\n".join(r[0] for r in uniq) + "\n")
    with (HERE / "dagger2_meta.tsv").open("w") as f:
        for i, (_, ghash, res_w, ply, sq, u, q) in enumerate(uniq):
            f.write(f"{500000 + i}\t{ghash}\t0\t{res_w:.1f}\t{ply}\t{sq}\t{u}\t{q}\n")


if __name__ == "__main__":
    main()
