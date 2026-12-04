"""Counterfactual in the fitted tables: for positions where the enemy queen is on the board, how much does the side's king-zone
sum change if the enemy queen were gone (switch to the 'enemy queen off' table, drop the queen itself)? Grouped by own king zone."""
import sys
import numpy as np
fit, zmap, scale, fens = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
L = open(fit).read().splitlines()
A = np.array([[float(x) for x in l.split()[1:]] for l in L[1:]])
mg, eg, cnt = A[:, 0] * scale, A[:, 1] * scale, A[:, 2]
mg[cnt < 30] = 0
zm = [int(x) for x in open(zmap).read().split()]
P = "PNBRQKpnbrqk"
groups = {"castled g1/h1 (b1/a1)": [], "f1/c1": [], "uncastled e1/d1": [], "stepped up e2/f2/d2/c2": [], "g2/h2/h3 shelter": [], "3rd rank e3-g3": [], "rank 4+": []}
def gname(kb):
    r = 8 - kb // 4; f = "hgfe"[kb % 4]
    s = f + str(r)
    if s in ("g1", "h1"): return "castled g1/h1 (b1/a1)"
    if s == "f1": return "f1/c1"
    if s == "e1": return "uncastled e1/d1"
    if s in ("e2", "f2"): return "stepped up e2/f2/d2/c2"
    if s in ("g2", "h2", "h3"): return "g2/h2/h3 shelter"
    if r == 3: return "3rd rank e3-g3"
    return "rank 4+"
for n, line in enumerate(open(fens)):
    if n >= 200000: break
    b = {}
    r = 7
    for row in line.split()[0].split("/"):
        f = 0
        for ch in row:
            if ch.isdigit(): f += int(ch)
            else: b[r * 8 + f] = P.index(ch); f += 1
        r -= 1
    for c in (0, 1):
        oq = 10 if c == 0 else 4
        if oq not in b.values(): continue
        ksq = [s for s, p in b.items() if p == (5 if c == 0 else 11)][0]
        ko = ksq ^ (56 if c else 0)
        mir = 7 if (ko & 7) < 4 else 0
        ff = (ko & 7) if (ko & 7) >= 4 else 7 - (ko & 7)
        kb = (7 - (ko >> 3)) * 4 + (7 - ff)
        z = zm[kb]
        tot = {0: 0.0, 1: 0.0}
        for q in (0, 1):
            for s, p in b.items():
                col, pt = p // 6, p % 6
                if pt == 5 and col == c: continue
                plane = 10 if pt == 5 else pt * 2 + (col != c)
                if q == 0 and plane == 9: continue  # the enemy queen is traded off
                i = (z * 2 + q) * 704 + plane * 64 + (((s ^ 56) if c else s) ^ mir)
                tot[q] += mg[i]
        groups[gname(kb)].append(tot[0] - tot[1])
for k, v in groups.items():
    if v: print(f"{k:28s} n={len(v):6d}  'enemy queen gone' changes this side's king-zone sum by {np.mean(v):+6.1f} mg (sd {np.std(v):.0f})")
