"""Bake 25 search/tempo/damping numbers into a copy of trees/g: bake_g.py NAME VALUES_JSON|tune"""
import json, os, subprocess, sys, shutil
name, vals = sys.argv[1], sys.argv[2]
d = f"trees/{name}"
if os.path.exists(d):
    shutil.rmtree(d)
shutil.copytree("trees/g", d, ignore=shutil.ignore_patterns("*.o", "stockfish", ".depend", "*.nnue"))
P = [x[0] for x in json.load(open("params25.json"))]
if vals == "tune":
    subprocess.run(["python3", "tools/apply_tp_g.py", f"{d}/src"], check=True)
    subprocess.run(["python3", "tools/gen_tp.py", "params25.json", f"{d}/src", "tunable"], check=True)
else:
    v = json.load(open(vals)); v = v.get("theta", v)
    r = {k: int(round(float(v[k]))) for k in P if k in v}
    json.dump(r, open(f"{d}/VALUES.json", "w"), indent=1)
    subprocess.run(["python3", "tools/apply_tp_g.py", f"{d}/src", "baked"], check=True)
    subprocess.run(["python3", "tools/gen_tp.py", "params25.json", f"{d}/src", "baked", f"{d}/VALUES.json"], check=True)
print("baked", d)
