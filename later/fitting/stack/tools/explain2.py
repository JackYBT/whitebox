"""Plain-English summary of an exact-offset (scheme 2) pair table.
usage: explain2.py FIT_PREFIX [SCALE_PCT] [TOP_PAIRS]  (needs FIT.h and FIT.cnt)"""
import re, sys
import numpy as np
pre = sys.argv[1]; scale = int(sys.argv[2]) if len(sys.argv) > 2 else 100; top = int(sys.argv[3]) if len(sys.argv) > 3 else 12
hdr = open(pre + ".h").read()
NB = int(re.search(r"constexpr int NB = (\d+);", hdr).group(1)); assert NB == 120
body = hdr[hdr.index("PF[2][6][6][NB][2] = {") + 22:]
PF = np.array(list(map(int, re.findall(r"-?\d+", body[:body.index("};")])))).reshape(2, 6, 6, NB, 2) * scale / 100
cnt = np.fromfile(pre + ".cnt", dtype=np.uint32).reshape(2, 6, 6, NB).astype(float)
N = 1.49e6  # training positions (approx)
T = ["pawn", "knight", "bishop", "rook", "queen", "king"]
def where(q):
    adx, dy = q // 15, q % 15 - 7
    side = "" if adx == 0 else f"{adx} file{'s' if adx > 1 else ''} to the side"
    fwd = "" if dy == 0 else (f"{dy} rank{'s' if dy > 1 else ''} in front" if dy > 0 else f"{-dy} rank{'s' if dy < -1 else ''} behind")
    return ", ".join(x for x in (fwd, side) if x)
imp = (cnt * np.abs(PF).mean(-1))
tot = imp.sum(-1)
order = np.dstack(np.unravel_index(np.argsort(-tot, axis=None), tot.shape))[0]
print(f"Total values (mg+eg, nonzero): {(PF != 0).sum()}; type-pairs used: {(tot > 0).sum()}")
for k, a, b in order[:top]:
    share = tot[k, a, b] / tot.sum()
    print(f"\n{T[a].upper()} with {'a FRIENDLY' if k == 0 else 'an ENEMY'} {T[b]} ({100*share:.1f}% of the table's total effect)")
    qs = np.argsort(-imp[k, a, b])[:4]
    for q in qs:
        mg, eg = PF[k, a, b, q]
        print(f"   other piece {where(q)}: {mg:+.0f} mg / {eg:+.0f} eg  (in {100*cnt[k,a,b,q]/N:.1f}% of positions, counted per pair)")
