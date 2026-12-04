"""Extract quiet positions reached in my own clock games (DAgger), label-ready.
usage: extract_dagger.py OUT_PREFIX MAX_PER_GAME TAG [TAG...]
Writes OUT.fens and OUT_meta.tsv (idx game_hash is_val result_w ply super_quiet u queens); is_val=1 for ~5% of games."""
import gzip, hashlib, random, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess
RE_HDR = re.compile(r'^\[(\w+) "([^"]*)"\]', re.M)
RE_COMMENT = re.compile(r'\{[^}]*\}')
RE_MOVENUM = re.compile(r'\d+\.+')

def parse_file(args):
    fpath, max_per_game, seed = args
    rng = random.Random(seed)
    raw = gzip.open(fpath, "rt", errors="replace").read()
    out = []
    for g_idx, chunk in enumerate(raw.split("[Event ")[1:]):
        hdrs = dict(RE_HDR.findall(chunk))
        res_w = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(hdrs.get("Result", ""))
        fen0 = hdrs.get("FEN")
        if res_w is None or not fen0: continue
        parts = chunk.split("\n\n", 1)
        if len(parts) < 2: continue
        body = RE_MOVENUM.sub(" ", RE_COMMENT.sub(" ", parts[1]))
        board = chess.Board(fen0)
        ghash = int(hashlib.blake2b(f"{fpath}:{g_idx}".encode(), digest_size=4).hexdigest(), 16)
        cands, prev_quiet, ply = [], False, 0
        for tok in body.split():
            if tok in ("1-0", "0-1", "1/2-1/2", "*"): break
            try: mv = board.parse_san(tok)
            except Exception: break
            cur_quiet = (not board.is_check()) and (not board.is_capture(mv)) and (mv.promotion is None)
            if ply >= 2 and cur_quiet and bin(board.occupied).count("1") >= 5:
                u = sum(len(board.pieces(p, c)) * w for p, w in ((chess.KNIGHT, 1), (chess.BISHOP, 1), (chess.ROOK, 2), (chess.QUEEN, 4)) for c in (True, False))
                q = len(board.pieces(chess.QUEEN, True)) + len(board.pieces(chess.QUEEN, False))
                cands.append((board.fen(), ghash, res_w, ply, 1 if prev_quiet else 0, min(u, 24), q))
            board.push(mv); prev_quiet = cur_quiet; ply += 1
        if len(cands) > max_per_game:
            step = len(cands) / max_per_game
            chosen = []
            for k in range(max_per_game):
                lo = int(k * step); hi = max(lo + 1, int((k + 1) * step))
                sub = cands[lo:hi]; sq = [c for c in sub if c[4] == 1]
                chosen.append(rng.choice(sq if sq else sub))
            cands = chosen
        out.extend(cands)
    return out

if __name__ == "__main__":
    out, mpg, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    files = [str(p) for t in tags for p in sorted(Path("games", t).glob("*.pgn.gz"))]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(parse_file, [(f, mpg, 7000 + i) for i, f in enumerate(files)], chunksize=4):
            rows.extend(part)
    seen = set(" ".join(l.split()[:4]) for l in open("analysis/v7.fens"))
    uniq = []
    for r in rows:
        k = " ".join(r[0].split()[:4])
        if k in seen: continue
        seen.add(k); uniq.append(r)
    Path(out + ".fens").write_text("\n".join(r[0] for r in uniq) + "\n")
    with open(out + "_meta.tsv", "w") as f:
        f.write("idx\tgame_hash\tis_val\tresult_w\tply\tsuper_quiet\tu\tqueens\n")
        for i, (_, gh, res, ply, sq, u, q) in enumerate(uniq):
            f.write(f"{i}\t{gh}\t{1 if gh % 20 == 0 else 0}\t{res:.1f}\t{ply}\t{sq}\t{u}\t{q}\n")
    print(f"files={len(files)} rows={len(rows)} unique_new={len(uniq)}")
