"""Sample positions from T3254-era classical clock games (combine-gemini-sf16 S1/S2/CONF_STC PGNs).
Two random non-check positions per game from ply 12..160, unique by board+stm. Usage: extract_pos.py OUT"""
import glob, gzip, io, random, sys
import chess.pgn
rng = random.Random(1203)
files = sorted(glob.glob("../../combine-gemini-sf16/games/S*/*.pgn.gz") + glob.glob("../../combine-gemini-sf16/games/CONF_STC/*.pgn.gz"))
seen, out = set(), []
for fn in files:
    txt = gzip.open(fn, "rt").read()
    pg = io.StringIO(txt)
    while True:
        g = chess.pgn.read_game(pg)
        if g is None:
            break
        b = g.board(); fens = []
        for i, mv in enumerate(g.mainline_moves()):
            b.push(mv)
            if 12 <= i <= 160 and not b.is_check() and not b.is_game_over():
                fens.append(b.fen())
        for f in rng.sample(fens, min(2, len(fens))):
            k = " ".join(f.split()[:2])
            if k not in seen:
                seen.add(k); out.append(f)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print(len(files), "files", len(out), "positions")
