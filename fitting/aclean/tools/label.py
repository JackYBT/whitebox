"""Run one engine command per FEN. Usage: label.py ENGINE CMD(comps|raw) IN OUT"""
import subprocess, sys
eng, cmd, inp, out = sys.argv[1:5]
p = subprocess.Popen(["nice", "-n", "10", eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
p.stdin.write("uci\nsetoption name Use NNUE value false\nisready\n" if cmd == "comps" else "uci\nisready\n")
for l in p.stdout:
    if l.startswith("readyok"):
        break
tag = "COMPS" if cmd == "comps" else "RAW"
res = []
for fen in open(inp).read().split("\n"):
    if not fen:
        continue
    p.stdin.write(f"position fen {fen}\n{cmd}\n")
    for l in p.stdout:
        if l.startswith(tag):
            res.append(l.split(None, 1)[1].strip()); break
p.stdin.write("quit\n"); p.wait()
open(out, "w").write("\n".join(res) + "\n")
print(len(res))
