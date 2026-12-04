"""Readable facts from a fitted king-zone table (values x scale, internal units; one endgame pawn = 208, middlegame pawn = 126)."""
import sys
import numpy as np
fit, zmap, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
L = open(fit).read().splitlines()
h = L[0].split(); meta = {h[i]: int(h[i + 1]) for i in range(0, len(h), 2)}
A = np.array([[float(x) for x in l.split()[1:]] for l in L[1:]])
mg, eg, cnt = A[:, 0] * scale, A[:, 1] * scale, A[:, 2]
zm = [int(x) for x in open(zmap).read().split()]
NZ = meta["NZ"]; Q = 2 if meta["groups"] & 2 else 1
PL = ["OwnP", "OppP", "OwnN", "OppN", "OwnB", "OppB", "OwnR", "OppR", "OwnQ", "OppQ", "OppK"]
def kb(sq):
    f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
    if f < 4: f = 7 - f
    return (7 - r) * 4 + (7 - f)
def S(s):
    return "abcdefgh".index(s[0]) + 8 * (int(s[1]) - 1)
def cell(ksq, q, plane, sq):
    z = zm[kb(ksq)] * Q + q
    i = z * 704 + PL.index(plane) * 64 + S(sq)
    return mg[i], eg[i], cnt[i]
names = {}
for k in range(32):
    names.setdefault(zm[k], []).append(k)
out = []
out.append("Zone groups (king squares on the e-h side; a-d mirror): " + " | ".join(
    ",".join("efgh"[7 - (k % 4) - 4] + str(8 - k // 4) for k in v) for _, v in sorted(names.items())))
for plane in ("OppQ", "OppR", "OwnQ", "OppP"):
    row = []
    for ksq in ("g1", "e1", "f2", "g2", "e2", "e3", "f4", "e5"):
        z = zm[kb(ksq)] * Q + (1 if Q == 2 else 0)
        sl = slice(z * 704 + PL.index(plane) * 64, z * 704 + PL.index(plane) * 64 + 64)
        w = cnt[sl]
        row.append(f"K{ksq}:{np.average(mg[sl], weights=w + 1e-9):+.0f}/{np.average(eg[sl], weights=w + 1e-9):+.0f}")
    out.append(f"avg value of {plane} (mg/eg, enemy queen on) by own king square: " + "  ".join(row))
def show(label, ksq, q, plane, sq):
    a, b, c = cell(ksq, q, plane, sq)
    out.append(f"{label}: king {ksq}, {plane} on {sq}, enemy queen {'on' if q else 'off'}: {a:+.0f} mg / {b:+.0f} eg (seen {int(c)}x)")
show("entombed rook", "g1", 1, "OwnR", "h1"); show("rook beside", "g1", 1, "OwnR", "f1"); show("rook h1, king home", "e1", 1, "OwnR", "h1")
show("shield pawn", "g1", 1, "OwnP", "g2"); show("shield pawn pushed", "g1", 1, "OwnP", "g3"); show("shield pawn pushed 2", "g1", 1, "OwnP", "g4")
show("enemy storm pawn", "g1", 1, "OppP", "g4"); show("enemy storm pawn", "g1", 1, "OppP", "h3"); show("enemy storm pawn, no enemy queen", "g1", 0, "OppP", "h3")
show("enemy queen near", "g1", 1, "OppQ", "h4"); show("enemy queen near, uncastled", "e1", 1, "OppQ", "h4")
show("enemy rook open file", "e1", 1, "OppR", "e8"); show("enemy rook, castled", "g1", 1, "OppR", "e8")
if meta["groups"] & 4:
    off = meta["offpp"]
    def pp(enemy, adf, rb, dr):
        i = off + ((enemy * 2 + adf) * 7 + (rb - 1)) * 7 + (dr + 3)
        return mg[i], eg[i]
    out.append("pawn pairs by rank of the rear/base pawn (mg/eg): phalanx (side by side) " + " ".join(f"r{r+1}:{pp(0,1,r,0)[0]:+.0f}/{pp(0,1,r,0)[1]:+.0f}" for r in range(1, 7)))
    out.append("  chain (partner one rank ahead, next file) " + " ".join(f"r{r+1}:{pp(0,1,r,1)[0]:+.0f}/{pp(0,1,r,1)[1]:+.0f}" for r in range(1, 7)))
    out.append("  doubled (partner one rank ahead, same file) " + " ".join(f"r{r+1}:{pp(0,0,r,1)[0]:+.0f}/{pp(0,0,r,1)[1]:+.0f}" for r in range(1, 7)))
    out.append("  blocked by enemy pawn (enemy directly ahead) " + " ".join(f"r{r+1}:{pp(1,0,r,1)[0]:+.0f}/{pp(1,0,r,1)[1]:+.0f}" for r in range(1, 7)))
    out.append("  lever (enemy pawn diagonally ahead) " + " ".join(f"r{r+1}:{pp(1,1,r,1)[0]:+.0f}/{pp(1,1,r,1)[1]:+.0f}" for r in range(1, 7)))
print("\n".join(out))
