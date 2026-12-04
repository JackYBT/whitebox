"""Parity check: engine (Mac build of a candidate) pair delta == fitter's prediction.
usage: check_tree.py CAND_BIN BASE_BIN FIT_PREFIX(.w + .h) SCHEME FAM SCALE NPOS"""
import re, struct, subprocess, sys, tempfile, os
import numpy as np
cand, basebin, fit, scheme, fam, scale, npos = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
NBS = [7, 56, 120, 20, 7]
NB = NBS[scheme]
D = 2 * 6 * 6 * NB
w = np.fromfile(fit + ".w", dtype=np.float64)
# use the rounded integer table exactly as the engine does
hdr = open(fit + ".h").read()
body = hdr[hdr.index("PF[2][6][6][NB][2] = {") + 22:]
nums = list(map(int, re.findall(r"-?\d+", body[:body.index("};")])))
assert len(nums) == 2 * D, (len(nums), 2 * D)
PF = np.array(nums).reshape(2, 6, 6, NB, 2)

def used(kind, ta, tb):
    if ta == 0 and tb == 0: return False
    if kind == 0 and ta == 5 and tb == 5: return False
    if kind == 1 and ta == tb: return False
    if fam == 1: return ta != 5 and tb != 5
    if fam == 2: return ta != 0 and tb != 0
    if fam == 3: return (ta == 0) != (tb == 0) and ta != 5 and tb != 5
    if fam == 4: return ta not in (0, 5) and tb not in (0, 5)
    if fam == 5: return (ta == 5) != (tb == 5)
    return True

def bucket(adx, dy):
    ady = abs(dy); d = max(adx, ady)
    if d == 0: return -1
    if scheme in (0, 4): return d - 1
    if scheme == 1:
        if adx == 0: cls = 0 if dy > 0 else 1
        elif dy == 0: cls = 2
        elif adx == ady: cls = 3 if dy > 0 else 4
        elif adx + ady == 3 and d == 2: cls = 5 if dy > 0 else 6
        else: cls = 7
        return (d - 1) * 8 + cls
    if scheme == 2: return adx * 15 + dy + 7
    if adx <= 2 and ady <= 2: return adx * 5 + dy + 2
    return 15 + d - 3

def delta(fen):
    pcs = []
    r, f = 7, 0
    for ch in fen.split()[0]:
        if ch == '/': r -= 1; f = 0; continue
        if ch.isdigit(): f += int(ch); continue
        c = 0 if ch.isupper() else 1
        pcs.append((c, "pnbrqk".index(ch.lower()), f, r)); f += 1
    mg = eg = 0
    for i, A in enumerate(pcs):
        for j, B in enumerate(pcs):
            if i == j: continue
            kind = 0 if A[0] == B[0] else 1
            if not used(kind, A[1], B[1]): continue
            adx = abs(B[2] - A[2]); dy = (B[3] - A[3]) if A[0] == 0 else (A[3] - B[3])
            b = bucket(adx, dy)
            if b < 0: continue
            s = 1 if A[0] == 0 else -1
            mg += s * PF[kind, A[1], B[1], b, 0]; eg += s * PF[kind, A[1], B[1], b, 1]
    return mg, eg

fens = [l.strip() for l in open("analysis/v7.fens") if l.strip()][:npos]
tmp = tempfile.mkdtemp()
open(f"{tmp}/f.txt", "w").write("\n".join(fens) + "\n")
def dump(b, out):
    subprocess.run([b], input=f"setoption name Use NNUE value false\npairdump {tmp}/f.txt {out}\nquit\n", text=True, capture_output=True, check=True)
    return np.fromfile(out, dtype=np.float32).reshape(-1, 6)
dc = dump(cand, f"{tmp}/c.bin"); db = dump(basebin, f"{tmp}/b.bin")
errs = []
for k, fen in enumerate(fens):
    if dc[k, 0] != 1 or db[k, 0] != 1: continue
    mg, eg = delta(fen)
    # engine expansion: per unordered pair value = sum of both ordered values, then * scale / 100 (truncation)
    ph = db[k, 2] / 128.0; r50 = (200 - db[k, 4]) / 214.0
    pred = (ph * mg * scale / 100 + (1 - ph) * db[k, 3] / 64 * eg * scale / 100) * r50
    errs.append((dc[k, 1] - db[k, 1]) - pred)
errs = np.array(errs)
print(f"n={len(errs)} mean_err={errs.mean():+.3f} mad={np.abs(errs).mean():.3f} p99={np.percentile(np.abs(errs),99):.2f} max={np.abs(errs).max():.2f}")
