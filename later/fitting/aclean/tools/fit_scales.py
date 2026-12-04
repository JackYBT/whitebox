"""Fit SF19 net static eval on SF16 classical eval components -> net-implied mg/eg scales (relative to material+psq).
Outputs fit/fit.json and prints a table."""
import json, numpy as np
pos = open("fit/pos.txt").read().split("\n")[:-1]
C = np.array([[float(x) for x in l.split()] for l in open("fit/comps.txt").read().split("\n")[:-1] if l != "none" ] , dtype=float) if False else None
rows, ys, keep = [], [], []
for f, c, r in zip(pos, open("fit/comps.txt").read().split("\n"), open("fit/raw.txt").read().split("\n")):
    if c == "none" or r == "none":
        continue
    c = [int(x) for x in c.split()]; r = [int(x) for x in r.split()]
    if c[0] == 1:
        continue
    stm = 1 if f.split()[1] == "w" else -1
    board = f.split()[0]
    units = sum(board.count(p) for p in "NBnb") + 2 * sum(board.count(p) for p in "Rr") + 4 * sum(board.count(p) for p in "Qq")
    tempo = min(32 + min(units, 24), 54)
    v, ph, sf, u, ve = c[1:6]
    comp = np.array(c[6:24]).reshape(9, 2)
    hang, spawn = c[24:26], c[26:28]
    sidx = 0 if stm == 1 else 1
    rows.append([ph, sf, u, ve, *comp.flatten(), stm, tempo, hang[sidx], spawn[sidx], hang[1 - sidx], spawn[1 - sidx], units])
    ys.append(r[2] * stm)  # net final, white POV
R = np.array(rows, float); y = np.array(ys, float)
ph, sf = R[:, 0], R[:, 1]
wm, we = ph / 128, (128 - ph) / 128 * sf / 64
comp = R[:, 4:22].reshape(-1, 9, 2)
names = ["psq", "imb", "pawn", "pieces", "mob", "king", "passed", "threats", "space"]
X, cols = [], []
for j, n in enumerate(names):
    X.append(comp[:, j, 0] * wm); cols.append(n + "_mg")
    if n != "space":
        X.append(comp[:, j, 1] * we); cols.append(n + "_eg")
X.append(R[:, 2] * wm + R[:, 3] * we); cols.append("winnable")
stm = R[:, 22]
X.append(stm * R[:, 23]); cols.append("tempo_T3254")
X.append(stm * R[:, 24]); cols.append("stm_hang")
X.append(stm * R[:, 25]); cols.append("stm_safepawn")
X.append(stm * R[:, 26]); cols.append("opp_hang")
X.append(stm * R[:, 27]); cols.append("opp_safepawn")
X = np.array(X).T
vcl = X[:, :len(names) * 2 - 1].sum(1) + X[:, len(names) * 2 - 1]
m = (np.abs(y) < 1200) & (np.abs(vcl) < 1200)
X, y = X[m], y[m]
def huber(X, y, k=150, it=20):
    w = np.ones(len(y))
    for _ in range(it):
        W = np.sqrt(w)
        b = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0]
        r = np.abs(y - X @ b); w = np.where(r < k, 1, k / np.maximum(r, 1e-9))
    return b
b = huber(X, y)
rng = np.random.default_rng(0); bs = []
for _ in range(30):
    i = rng.integers(0, len(y), len(y)); bs.append(huber(X[i], y[i], it=8))
se = np.std(bs, 0)
res = {"n": int(m.sum()), "coef": dict(zip(cols, b.tolist())), "se": dict(zip(cols, se.tolist()))}
pm, pe = b[0], b[1]
print(f"n={m.sum()}  material/psq coef mg={pm:.3f} eg={pe:.3f} (net units per classical unit)")
scales = {}
for i, c in enumerate(cols):
    ref = pm if c.endswith("_mg") else pe if c.endswith("_eg") else (pm + pe) / 2
    print(f"{c:14s} coef {b[i]:8.3f} ± {se[i]:.3f}   relative {b[i]/ref:6.3f}")
    scales[c] = b[i] / ref
res["relative"] = scales
json.dump(res, open("fit/fit.json", "w"), indent=1)
