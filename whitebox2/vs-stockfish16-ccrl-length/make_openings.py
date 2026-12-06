import sys, chess.pgn, random, hashlib
src, out = sys.argv[1], sys.argv[2]
games = []
with open(src) as f:
    while (g := chess.pgn.read_game(f)) is not None:
        b = g.board()
        for m in g.mainline_moves(): b.push(m)
        games.append(b.epd())
rng = random.Random(20261206)
pick = rng.sample(range(len(games)), 200)
seen=set(); lines=[]
for i in pick:
    assert games[i] not in seen; seen.add(games[i]); lines.append(games[i])
open(out,'w').write('\n'.join(lines)+'\n')
print(len(games), 'games; wrote', len(lines), hashlib.sha256(open(out,'rb').read()).hexdigest())
