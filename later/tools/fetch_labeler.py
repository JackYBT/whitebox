#!/usr/bin/env python3
"""Optional: fetch and build the pinned official SF19 black-box labeller."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import platform
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from build import ROOT, limits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build-labeler")
    args = parser.parse_args()
    limits()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = json.loads((ROOT / "docs/labeler-provenance.json").read_text())
    commit = provenance["git_commit"]
    request = urllib.request.Request("https://codeload.github.com/official-stockfish/Stockfish/tar.gz/" + commit, headers={"User-Agent": "engine-release-reproduction"})
    archive = urllib.request.urlopen(request, timeout=90).read()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        for member in source.getmembers():
            if not member.isfile():
                continue
            rel = Path(*Path(member.name).parts[1:])
            if ".." in rel.parts or rel.is_absolute():
                raise ValueError("Invalid source archive path")
            path = output / "source" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.extractfile(member).read())
    net = provenance["default_net"]
    data = urllib.request.urlopen("https://tests.stockfishchess.org/api/nn/" + net, timeout=180).read()
    if hashlib.sha256(data).hexdigest() != provenance["default_net_sha256"]:
        raise ValueError("Official network checksum mismatch")
    (output / net).write_bytes(data)
    arch = "apple-silicon" if platform.system() == "Darwin" and platform.machine() == "arm64" else ("armv8" if platform.machine() in ("arm64", "aarch64") else "x86-64-sse41-popcnt")
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("Install a C++ compiler")
    subprocess.run(["make", "-j4", "all", "ARCH=" + arch, "COMP=" + ("clang" if "clang" in cxx else "gcc"), "CXX=" + cxx, "EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF"], cwd=output / "source/src", check=True)
    shutil.copy2(output / "source/src/stockfish", output / "stockfish19")
    print("Optional labeller and verified network are ready in the chosen output directory.")


if __name__ == "__main__":
    main()
