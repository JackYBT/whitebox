"""Summarise an SPSA chain: ./py.sh spsa_report.py CHAIN"""
import json, sys, math
from pathlib import Path
H = Path(__file__).resolve().parent
S = json.loads((H / "spsa" / f"{sys.argv[1]}.state.json").read_text())
P = json.loads((H / "params.json").read_text())
N = S["N"]; k = S["k"]
el = (time.time() if False else 0)
print(f"chain {sys.argv[1]} k={k}/{N} ok={S['tasks_ok']} fail={S['tasks_fail']} W/D/L={S['W']}/{S['D']}/{S['L']}")
for name, d, lo, hi, c_end, desc in P:
    if name not in S["theta"]: continue
    th = S["theta"][name]; st = S["init"].get(name, d)
    # noise scale of the total move: r_end*c_end*sqrt(k*0.6)*... approximate as c_end*0.002*sqrt(k)*~(A+N)/(..) -> use c_end-units
    z = (th - st) / c_end
    print(f"{name:14s} {st:8.1f} -> {th:8.2f}  ({z:+5.2f} c)  {desc}")
