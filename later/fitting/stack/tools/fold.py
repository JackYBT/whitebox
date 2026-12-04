"""Fold the fitted exact-offset table into its identifiable form (each pair counted once) at the engine scale.
usage: fold.py FIT_PREFIX SCALE OUT.json -> prints value counts and top entries in plain English."""
import json, re, sys
import numpy as np
pre, scale, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
hdr = open(pre + ".h").read()
body = hdr[hdr.index("PF[2][6][6][NB][2] = {") + 22:]
PF = np.array(list(map(int, re.findall(r"-?\d+", body[:body.index("};")])))).reshape(2, 6, 6, 120, 2).astype(float)
cnt = np.fromfile(pre + ".cnt", dtype=np.uint32).reshape(2, 6, 6, 120).astype(float)
T = ["pawn", "knight", "bishop", "rook", "queen", "king"]
def q(adx, dy): return adx * 15 + dy + 7
entries = []
for a in range(6):
    for b in range(a, 6):
        for adx in range(8):
            for dy in range(-7, 8):
                if adx == 0 and dy == 0: continue
                # friendly: value of the pair = f(a,b,o) + f(b,a,-o)  (seen from piece a)
                if a == b and (dy < 0 or (dy == 0 and False)): continue
                v = PF[0, a, b, q(adx, dy)] + PF[0, b, a, q(adx, -dy)]
                if a == b: v = PF[0, a, a, q(adx, dy)] + PF[0, a, a, q(adx, -dy)] if dy != 0 else 2 * PF[0, a, a, q(adx, 0)]
                n = cnt[0, a, b, q(adx, dy)]
                entries.append(("friendly", T[a], T[b], adx, dy, *(np.round(v * scale / 100)), n))
for a in range(6):
    for b in range(6):
        if a == b: continue
        for adx in range(8):
            for dy in range(-7, 8):
                if adx == 0 and dy == 0: continue
                # enemy pair (a owned by the side to score, b enemy): f(a,b,o) - f(b,a,o)
                if a > b: continue
                v = PF[1, a, b, q(adx, dy)] - PF[1, b, a, q(adx, dy)]
                entries.append(("enemy", T[a], T[b], adx, dy, *(np.round(v * scale / 100)), cnt[1, a, b, q(adx, dy)]))
nz = [e for e in entries if e[5] != 0 or e[6] != 0]
vals = sum(int(e[5] != 0) + int(e[6] != 0) for e in entries)
print(f"identifiable slots={len(entries)} slots_nonzero={len(nz)} nonzero_values(mg+eg)={vals}")
N = 1.49e6
def where(adx, dy):
    s = []
    if dy: s.append(f"{abs(dy)} rank{'s' if abs(dy) > 1 else ''} {'in front of' if dy > 0 else 'behind'}")
    if adx: s.append(f"{adx} file{'s' if adx > 1 else ''} to the side")
    return " and ".join(s)
imp = sorted(nz, key=lambda e: -(abs(e[5]) + abs(e[6])) / 2 * e[7])
lines = []
for e in imp[:30]:
    kind, a, b, adx, dy, mg, eg, n = e
    lines.append(f"{a} + {kind} {b} {where(adx, dy)} the {a}: {mg:+.0f} mg / {eg:+.0f} eg for the {a}'s side (pair present in {100*n/N:.0f}% of positions)")
print("\n".join(lines))
json.dump({"slots": len(entries), "nonzero_slots": len(nz), "nonzero_values": int(vals), "top": lines,
           "per_pair": {f"{e[0]}:{e[1]}-{e[2]}": 0 for e in []}}, open(out, "w"), indent=1)
