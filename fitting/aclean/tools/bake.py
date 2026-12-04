"""Bake SPSA values into a clean tree: bake.py NAME VALUES_JSON  -> trees/NAME (SF16 + T3254 + named numbers as constants)"""
import json, os, subprocess, sys, shutil
name, vals = sys.argv[1], sys.argv[2]
d = f"trees/{name}"
if os.path.exists(d):
    shutil.rmtree(d)
shutil.copytree("trees/base", d, ignore=shutil.ignore_patterns("*.o", "stockfish", ".depend"))
v = json.load(open(vals)); v = v.get("theta", v)
r = {k: int(round(x)) for k, x in v.items()}
json.dump(r, open(f"{d}/VALUES.json", "w"), indent=1)
subprocess.run(["python3", "tools/apply_tp.py", f"{d}/src", "baked"], check=True)
subprocess.run(["python3", "tools/gen_tp.py", "params.json", f"{d}/src", "baked", f"{d}/VALUES.json"], check=True)
print("baked", d)
