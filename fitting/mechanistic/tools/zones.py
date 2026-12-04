"""Mechanistic king-zone discovery (WEIGHT READ, discovery only; nothing here enters the engine).

Starts from the stored first-order responses computed using SF19 HalfKAv2_hm weights
and the mean quiet-position output Jacobian; see discovery/INPUTS.json and DISCOVERY.md. For every half-mirrored king bucket
(own king on e..h after mirroring) we compute the first-order value the net gives each (piece plane, square):
    eff[kb, plane, sq, phase_bucket] = psqt/32 + ft_w[kb,plane,sq,:] . J_sym[phase_bucket,:]
then cluster the 32 king buckets by how differently they value pieces (centred across buckets,
weighted by how often each oriented (plane, square) is occupied in real positions).
"""
import sys
from pathlib import Path

import numpy as np

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--responses", type=Path, default=Path(__file__).resolve().parents[1] / "discovery/effective.f64")
parser.add_argument("--fens", type=Path, default=Path(__file__).resolve().parents[1] / "discovery/occupancy.fens")
parser.add_argument("--out", type=Path, required=True)
a = parser.parse_args()
OUT = a.out
OUT.mkdir(parents=True, exist_ok=False)
eff = np.fromfile(a.responses, dtype="<f8").reshape(32, 11, 64, 8)

# phase views: middlegame = buckets 5..7 (21-32 pieces), endgame = buckets 1..3 (5-16 pieces)
mg = eff[..., 5:8].mean(-1)
eg = eff[..., 1:4].mean(-1)

# occupancy weights in the oriented frame, from 100k corpus positions
occ = np.zeros((11, 64))
fens = a.fens.read_text().splitlines()[:100000]
PL = {"P": 0, "N": 2, "B": 4, "R": 6, "Q": 8, "K": 10}
for f in fens[::1]:
    board, stm = f.split()[0], f.split()[1]
    rows = board.split("/")
    sqs = []
    for ri, row in enumerate(rows):
        r = 7 - ri
        fi = 0
        for ch in row:
            if ch.isdigit():
                fi += int(ch)
            else:
                sqs.append((ch, r * 8 + fi))
                fi += 1
    for persp in (0, 1):  # 0 = white, 1 = black
        ksq = [s for ch, s in sqs if ch == ("K" if persp == 0 else "k")][0]
        if persp == 1:
            ksq ^= 56
        mir = 7 if (ksq & 7) < 4 else 0
        for ch, s in sqs:
            own = ch.isupper() == (persp == 0)
            if ch.upper() == "K" and own:
                continue
            o = (s ^ (56 if persp == 1 else 0)) ^ mir
            pl = PL[ch.upper()] + (0 if own or ch.upper() == "K" else 1)
            occ[pl, o] += 1
occ /= occ.sum()
wts = np.sqrt(occ)[None, :10, :]

def kb_name(kb):
    r = 7 - kb // 4
    f = 7 - kb % 4
    return "efgh"[f - 4] + str(r + 1)

X = np.concatenate([(mg[:, :10] - mg[:, :10].mean(0)) * wts, (eg[:, :10] - eg[:, :10].mean(0)) * wts], axis=1).reshape(32, -1)
tot = (X ** 2).sum()
try:
    from scipy.cluster.hierarchy import fcluster, linkage
except ImportError:
    linkage = None
Z = linkage(X, method="ward") if linkage else None
lines = ["K  explained  zones (king squares mirrored to e..h; a..d files share the mirrored zone)"]
for k in (range(1, 17) if Z is not None else []):
    lab = fcluster(Z, k, criterion="maxclust")
    within = sum(((X[lab == c] - X[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab))
    zs = {}
    for kb in range(32):
        zs.setdefault(lab[kb], []).append(kb_name(kb))
    desc = " | ".join(",".join(sorted(v, key=lambda s: (s[1], s[0]))) for v in sorted(zs.values(), key=lambda v: min(int(s[1]) * 10 + "efgh".index(s[0]) for s in v)))
    lines.append(f"{k:2d} {1 - within / tot:6.3f}  {desc}")
    np.save(OUT / f"zones_k{k}.npy", lab)
# variance of each king bucket from the mean (how special each king square is)
dev = np.sqrt((X ** 2).sum(1))
lines.append("per-bucket distance from mean: " + " ".join(f"{kb_name(kb)}:{dev[kb]:.1f}" for kb in np.argsort(-dev)))
# fraction of variance by plane
Xp = np.concatenate([(mg[:, :10] - mg[:, :10].mean(0)) * wts, (eg[:, :10] - eg[:, :10].mean(0)) * wts], axis=2)
lines.append("variance share by plane: " + " ".join(f"{n}:{(Xp[:, i] ** 2).sum() / tot:.3f}" for i, n in enumerate(["OwnP","OppP","OwnN","OppN","OwnB","OppB","OwnR","OppR","OwnQ","OppQ"])))
(OUT / "zones.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- frequency-weighted version: zones should be fine where kings actually stand ----
freq = np.zeros(32)
for f in fens:
    board = f.split()[0]
    rows = board.split("/")
    for ri, row in enumerate(rows):
        r = 7 - ri
        fi = 0
        for ch in row:
            if ch.isdigit():
                fi += int(ch)
                continue
            if ch in "Kk":
                rr = r if ch == "K" else 7 - r
                ff = fi if fi >= 4 else 7 - fi
                freq[(7 - rr) * 4 + (7 - ff)] += 1
            fi += 1
freq /= freq.sum()
mu = (X * freq[:, None]).sum(0) / freq.sum()
Xc = X - mu
totw = (freq[:, None] * Xc ** 2).sum()
rng = np.random.default_rng(0)
lines2 = ["king-bucket frequency: " + " ".join(f"{kb_name(kb)}:{100*freq[kb]:.1f}%" for kb in np.argsort(-freq))]
lines2.append("K  weighted-explained  zones (frequency-weighted k-means, 64 restarts)")
for k in range(2, 17):
    best = None
    for rep in range(64):
        cent = Xc[rng.choice(32, k, replace=False, p=freq)] if rep else Xc[np.argsort(-freq)[:k]]
        for it in range(100):
            d = ((Xc[:, None, :] - cent[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            new = np.stack([(Xc[lab == c] * freq[lab == c, None]).sum(0) / freq[lab == c].sum() if (lab == c).any() else cent[c] for c in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        within = (freq * ((Xc - cent[lab]) ** 2).sum(1)).sum()
        if best is None or within < best[0]:
            best = (within, lab.copy())
    lab = best[1]
    zs = {}
    for kb in range(32):
        zs.setdefault(lab[kb], []).append(kb_name(kb))
    desc = " | ".join(",".join(sorted(v, key=lambda s: (s[1], s[0]))) for v in sorted(zs.values(), key=lambda v: min(int(s[1]) * 10 + "efgh".index(s[0]) for s in v)))
    lines2.append(f"{k:2d} {1 - best[0] / totw:6.3f}  {desc}")
    np.save(OUT / f"wzones_k{k}.npy", lab)
(OUT / "wzones.txt").write_text("\n".join(lines2) + "\n")
print("\n".join(lines2))
