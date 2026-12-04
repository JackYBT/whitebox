"""Port Grok's rf1 (night-20261203/grok/trees/rf1: 182 material-pair numbers + 144 rank/file placement numbers,
fitted by Grok on T3254) unchanged onto another SF16-classical tree. Same two insertion points as Grok's diff.
usage: patch_rf1.py <src_dir>"""
import shutil, sys
from pathlib import Path
src = Path(sys.argv[1])
RF1 = Path(__file__).resolve().parents[1] / "alternatives/rf1"
for f in ("free.h", "free_w.h"):
    shutil.copy(RF1 / f, src / f)
def sub(path, old, new):
    p = src / path; t = p.read_text(); assert t.count(old) == 1, (path, old[:50]); p.write_text(t.replace(old, new))
sub("material.cpp", '#include "material.h"\n', '#include "material.h"\n#include "free.h"\n')
sub("material.cpp", "  e->score = (imbalance<WHITE>(pieceCount) - imbalance<BLACK>(pieceCount)) / 16;\n",
    "  e->score = (imbalance<WHITE>(pieceCount) - imbalance<BLACK>(pieceCount)) / 16 + Free::material(pos);\n")
sub("psqt.cpp", '#include "types.h"\n', '#include "types.h"\n#include "free.h"\n')
sub("psqt.cpp", "                                                 : Bonus[pc][rank_of(s)][f]);\n",
    "                                                 : Bonus[pc][rank_of(s)][f])\n                 + Free::psq(type_of(pc), s);\n")
print("rf1 ported to", src)
