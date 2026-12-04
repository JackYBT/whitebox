"""Fishtest-style SPSA driver, adapted to one local match at a time.

Usage: ./py.sh spsa.py CHAIN N_PAIRS TC [INIT_JSON]
State: spsa/CHAIN.state.json (resumable), log: spsa/CHAIN.jsonl
Each task plays P opening pairs (2P games) theta+c*delta (engine A) vs theta-c*delta (engine B).
Update (per pair, fishtest): theta_i += a_k / c_k,i * (W - L) * delta_i, with
  c_k = c_end * (N / (k+1))^0.101,  a_k = r_end * c_end^2 * ((A + N) / (A + k + 1))^0.602,  A = N / 10, r_end = 0.002.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

from local_spsa_backend import play

HERE = Path(__file__).resolve().parent
CHAIN, N, TC = sys.argv[1], int(sys.argv[2]), sys.argv[3]
INIT = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) > 4 else {}
import os
P, K, R_END, A = 16, int(os.environ.get("SPSA_K", 1)), 0.002, N / 10
ALLP = json.loads((HERE / os.environ.get("SPSA_PARAMS", "params.json")).read_text())
ENG = os.environ.get("SPSA_ENG", "tune")
SUB = set(os.environ["SPSA_SUBSET"].split(",")) if os.environ.get("SPSA_SUBSET") else None
PARAMS = [p for p in ALLP if SUB is None or p[0] in SUB]
FIXED = {p[0]: int(round(float(INIT.get(p[0], p[1])))) for p in ALLP if SUB is not None and p[0] not in SUB}
BOOK = [l for l in (HERE / "book/spsa.txt").read_text().splitlines() if l.strip()]
ST = HERE / "spsa" / f"{CHAIN}.state.json"
LOG = HERE / "spsa" / f"{CHAIN}.jsonl"

if ST.exists():
    S = json.loads(ST.read_text())
else:
    S = {"theta": {p[0]: float(INIT.get(p[0], p[1])) for p in PARAMS}, "k": 0, "N": N, "tc": TC,
         "tasks_ok": 0, "tasks_fail": 0, "W": 0, "D": 0, "L": 0, "start": time.time(), "init": INIT, "fixed": FIXED}
import hashlib
rng = random.Random(int.from_bytes(hashlib.sha256(CHAIN.encode()).digest()[:4], "little") + S["k"])
assert K == 1, "The release local backend runs one match at a time"


def ck(c_end: float, k: int) -> float:
    return c_end * (N / (k + 1)) ** 0.101


def ak(c_end: float, k: int) -> float:
    return R_END * c_end ** 2 * ((A + N) / (A + k + 1)) ** 0.602


def rnd(x: float) -> int:
    return int(math.floor(x + rng.random()))


def dispatch(k: int):
    delta = {p[0]: rng.choice((-1, 1)) for p in PARAMS}
    plus, minus = dict(FIXED), dict(FIXED)
    for name, d, lo, hi, c_end, _ in PARAMS:
        c = ck(c_end, k)
        th = S["theta"][name]
        plus[name] = min(hi, max(lo, rnd(th + c * delta[name])))
        minus[name] = min(hi, max(lo, rnd(th - c * delta[name])))
    fens = rng.sample(BOOK, P)
    task = {"id": f"{CHAIN}-{k}", "tc": TC, "fens": fens, "plus": plus, "minus": minus, "conc": 1, "eng": ENG,
            "srand": rng.randrange(1 << 30)}
    return play.spawn(task), delta, k


def save():
    tmp = ST.with_suffix(".tmp")
    tmp.write_text(json.dumps(S, indent=1))
    tmp.replace(ST)


inflight = []
kd = S["k"]
while S["k"] < N or inflight:
    while len(inflight) < K and kd < N:
        inflight.append(dispatch(kd))
        kd += P
    time.sleep(8)
    still = []
    for call, delta, k in inflight:
        try:
            res = call.get(timeout=0)
        except TimeoutError:
            still.append((call, delta, k)); continue
        except Exception as e:
            S["tasks_fail"] += 1
            with LOG.open("a") as f:
                f.write(json.dumps({"k": k, "fail": repr(e)[:300]}) + "\n")
            if kd < N or True:
                still.append(dispatch(k))
            continue
        if res["n"] < 2 * P - 2 or res["rc"] != 0:
            S["tasks_fail"] += 1
            with LOG.open("a") as f:
                f.write(json.dumps({"k": k, "bad": res["n"], "rc": res["rc"], "tail": res["tail"][-300:]}) + "\n")
            still.append(dispatch(k)); continue
        result = res["W"] - res["L"]
        for name, d, lo, hi, c_end, _ in PARAMS:
            S["theta"][name] = min(hi, max(lo, S["theta"][name] + ak(c_end, k) / ck(c_end, k) * result * delta[name]))
        S["k"] += P
        S["tasks_ok"] += 1
        for x in "WDL":
            S[x] += res[x]
        with LOG.open("a") as f:
            f.write(json.dumps({"k": k, "W": res["W"], "D": res["D"], "L": res["L"], "t": round(time.time()),
                                "theta": {n: round(v, 2) for n, v in S["theta"].items()} if S["tasks_ok"] % 25 == 0 else None}) + "\n")
        save()
    inflight = still
save()
print("SPSA done", CHAIN, S["k"])
