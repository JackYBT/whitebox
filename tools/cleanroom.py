#!/usr/bin/env python3
"""Copy the release to a new directory, then rebuild and replay without source-tree dependencies."""
from __future__ import annotations
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("Use a fresh directory outside the source checkout")
    def ignore(directory: str, names: list[str]) -> list[str]:
        excluded = [name for name in names if name in (".git", ".venv", "__pycache__") or name.endswith(".pyc")]
        if Path(directory) == ROOT:
            excluded += [name for name in names if (ROOT / name).is_dir() and name.startswith(("build", "replay"))]
        if Path(directory) == ROOT / "data" and "unpacked" in names:
            excluded.append("unpacked")
        return excluded
    shutil.copytree(ROOT, destination, ignore=ignore)
    commands = [
        ["tools/verify_checksums.py"],
        ["tools/build.py", "--all", "--jobs", str(args.jobs)],
        ["tools/refold.py"],
        ["tools/rebuild_aclean.py"],
        ["tools/check_components.py"],
        ["tools/fit_smoke.py"],
        ["tools/reproduce.py", "--skip-build", "--pairs", str(args.pairs)],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=destination, check=True)
    result = {"pass": True, "source": "release payload copied without repository history or build products", "commands": commands, "network_used_for_build_or_match": False, "build": json.loads((destination / "build/BUILD.json").read_text()), "match": json.loads((destination / "replay/RESULT.json").read_text()), "fit_smoke": json.loads((destination / "build-fit-smoke/RESULT.json").read_text())}
    (destination / "CLEANROOM.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
