"""Port Claude's AClean (night-20261203/claude/SUBMIT.diff: 26 retuned search/eval numbers in src/tp.h) onto a
Gemini-champion tree. 8 of 10 evaluate.cpp hunks + search.cpp + tp.h apply with `patch`; the two hunks that wrap eval
terms in percent scales are re-applied here by anchor for the terms AClean changes from 100% (mobility eg 95,
king mg 94, threats 104/105, space mg 96). Terms whose AClean scale is 100% are left unwrapped (identical result).
usage: patch_aclean.py <tree_dir>"""
import subprocess, sys
from pathlib import Path
tree = Path(sys.argv[1])
DIFF = Path(__file__).resolve().parents[3] / "patches/AClean-on-T3254.diff"
r = subprocess.run(["patch", "-p1", "-s", "--no-backup-if-mismatch", "-r", "-"], cwd=tree, stdin=open(DIFF), capture_output=True, text=True)
assert r.returncode == 1 and "2 out of 10 hunks failed" in (r.stdout + r.stderr).lower(), r.stdout + r.stderr
src = tree / "src"
def sub(path, old, new):
    p = src / path; t = p.read_text(); assert t.count(old) == 1, (path, old[:60]); p.write_text(t.replace(old, new))
sub("evaluate.cpp", "    score += mobility[WHITE] - mobility[BLACK];\n",
    "    score += sc(mobility[WHITE] - mobility[BLACK], TP::MobMg, TP::MobEg);\n")
sub("evaluate.cpp", "    score +=  king<   WHITE>() - king<   BLACK>()\n            + passed< WHITE>() - passed< BLACK>();\n",
    "    score +=  sc(king<   WHITE>() - king<   BLACK>(), TP::KingMg, TP::KingEg)\n            + sc(passed< WHITE>() - passed< BLACK>(), TP::PassMg, TP::PassEg);\n")
sub("evaluate.cpp", "    score +=  threats<WHITE>() - threats<BLACK>()\n            + space<  WHITE>() - space<  BLACK>();\n",
    "    score +=  sc(threats<WHITE>() - threats<BLACK>(), TP::ThrMg, TP::ThrEg)\n            + sc(space<  WHITE>() - space<  BLACK>(), TP::SpaceMg, 100);\n")
assert not list(src.glob("*.rej")) and not list(src.glob("*.orig"))
print("AClean ported to", tree)
