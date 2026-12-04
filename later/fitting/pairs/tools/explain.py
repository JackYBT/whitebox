"""Plain-English dump of the biggest entries of a scheme-1 (distance x line type) pair table.
usage: explain.py FIT.h [TOP]"""
import re, sys
import numpy as np
hdr = open(sys.argv[1]).read(); top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
NB = int(re.search(r"constexpr int NB = (\d+);", hdr).group(1))
body = hdr[hdr.index("PF[2][6][6][NB][2] = {") + 22:]
PF = np.array(list(map(int, re.findall(r"-?\d+", body[:body.index("};")])))).reshape(2, 6, 6, NB, 2)
T = ["pawn", "knight", "bishop", "rook", "queen", "king"]
CLS = ["same file, in front", "same file, behind", "same rank", "same diagonal, in front", "same diagonal, behind",
       "knight-jump away, in front", "knight-jump away, behind", "elsewhere"]
rows = []
for k in range(2):
    for a in range(6):
        for b in range(6):
            for q in range(NB):
                mg, eg = PF[k, a, b, q]
                if mg == 0 and eg == 0: continue
                d, c = q // 8 + 1, q % 8
                rows.append((abs(mg) + abs(eg), f"{T[a]} with {'a friendly' if k == 0 else 'an enemy'} {T[b]} {CLS[c]} at distance {d}: {mg:+d} mg / {eg:+d} eg"))
rows.sort(reverse=True)
for _, s in rows[:top]: print(s)
