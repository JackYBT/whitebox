#!/usr/bin/env python3
"""Build classical engines, match runner, and fitters using only bundled source."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAINS = {
    "sf16": [], "t3254": ["T3254"],
    "w5": ["w5-on-sf16"], "w8": ["w8-on-sf16"], "w9": ["w9-on-sf16"],
    "w10": ["w10-on-sf16"], "F": ["T3254", "F-on-T3254"],
    "aclean": ["T3254", "AClean-on-T3254"],
    "pairs-t3254": ["T3254", "pairs-on-T3254"],
    "pairs-w8": ["w8-on-sf16", "pairs-on-w8"],
    "minimalist": ["T3254", "minimalist-on-T3254"],
    "tune": ["T3254"],
}


def limits() -> None:
    if hasattr(os, "getpriority"):
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < 10:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "FIT_THREADS"):
        os.environ[key] = "4"


def materialize(name: str, target: Path, brand: bool = True) -> None:
    if target.exists():
        raise FileExistsError("Build source exists; select a new --out directory.")
    shutil.copytree(ROOT / "engine/stockfish16", target)
    for pat in CHAINS[name]:
        subprocess.run(["patch", "-p1", "--batch", "--forward", "-i", str(ROOT / "patches" / (pat + ".diff"))], cwd=target, check=True, stdout=subprocess.DEVNULL)
    if name == "tune":
        import sys
        tools = ROOT / "fitting/aclean/tools"
        subprocess.run([sys.executable, str(tools / "apply_tp.py"), str(target / "src")], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, str(tools / "gen_tp.py"), str(ROOT / "fitting/aclean/params.json"), str(target / "src"), "tunable"], check=True, stdout=subprocess.DEVNULL)
    if brand:
        p = target / "src/misc.cpp"
        text = p.read_text()
        start = text.index("string engine_info(bool to_uci) {")
        end = text.index("\n}\n", start) + 3
        replacement = ('string engine_info(bool to_uci) {\n'
                       '  return string("WhiteBox") + (to_uci ? "\\nid author " : " by ")\n'
                       '      + "the Stockfish developers and WhiteBox contributors (see AUTHORS and NOTICE)";\n}\n')
        p.write_text(text[:start] + replacement + text[end:])
        p = target / "src/ucioption.cpp"
        text = p.read_text()
        old = 'o["Use NNUE"]              << Option(true, on_use_NNUE);'
        assert text.count(old) == 1
        p.write_text(text.replace(old, old.replace("Option(true", "Option(false")))


def run_logged(cmd: list[str], cwd: Path, log: Path) -> None:
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print("\n".join(log.read_text().splitlines()[-30:]))
        raise RuntimeError("Build failed: " + log.name)


def build(names: list[str], out: Path, jobs: int = 4, arch: str | None = None, extras: bool = True) -> dict:
    limits()
    if not 1 <= jobs <= 4:
        raise ValueError("jobs must be between one and four")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "bin").mkdir(exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "src").mkdir(exist_ok=True)
    if not arch:
        arch = "apple-silicon" if platform.system() == "Darwin" and platform.machine() == "arm64" else ("armv8" if platform.machine() in ("aarch64", "arm64") else "x86-64-sse41-popcnt")
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        raise RuntimeError("Install a C++17 compiler and make first.")
    comp = "clang" if "clang" in Path(cxx).name else "gcc"
    manifest = {"arch": arch, "jobs": jobs, "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0], "binaries": {}}
    # Obsolete LLVM option in the historical Makefile is unsupported by current clang.
    wrapper = out / "compiler.py"
    wrapper.write_text('#!/usr/bin/env python3\nimport os, sys\na=[x for x in sys.argv[1:] if x != "-fexperimental-new-pass-manager"]\nos.execv(' + repr(cxx) + ', [' + repr(cxx) + ', *a])\n')
    wrapper.chmod(0o755)
    for name in names:
        dst = out / "src" / name
        materialize(name, dst)
        cmd = ["make", "-j" + str(jobs), "all", "ARCH=" + arch, "COMP=" + comp, "CXX=" + str(wrapper), "optimize=yes", "debug=no", "lto=no", "EXTRACXXFLAGS=-DNNUE_EMBEDDING_OFF -fno-fast-math"]
        run_logged(cmd, dst / "src", out / "logs" / (name + ".log"))
        binary = out / "bin" / name
        shutil.copy2(dst / "src/stockfish", binary)
        manifest["binaries"][name] = hashlib.sha256(binary.read_bytes()).hexdigest()
        print("Built", name, manifest["binaries"][name], flush=True)
    if extras:
        fc = out / "src/fastchess"
        shutil.copytree(ROOT / "vendor/fastchess", fc)
        run_logged(["make", "-j" + str(jobs), "CXX=" + cxx, "NATIVE=", "EXE=fastchess"], fc, out / "logs/fastchess.log")
        shutil.copy2(fc / "fastchess", out / "bin/fastchess")
        for name, src in (("train_tables_r4", "fitting/gemini/analysis/train_tables_r4.cpp"), ("fit_pairs", "fitting/pairs/tools/fit_pairs.cpp")):
            run_logged([cxx, "-O3", "-std=c++17", "-pthread", str(ROOT / src), "-o", str(out / "bin" / name)], ROOT, out / "logs" / (name + ".log"))
        for name in ("fastchess", "train_tables_r4", "fit_pairs"):
            manifest["binaries"][name] = hashlib.sha256((out / "bin" / name).read_bytes()).hexdigest()
    (out / "BUILD.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", metavar="VARIANT", help="one or more of: " + ", ".join(sorted(CHAINS)))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--arch")
    parser.add_argument("--engines-only", action="store_true")
    args = parser.parse_args()
    if any(name not in CHAINS for name in args.variants):
        parser.error("unknown engine variant")
    names = list(CHAINS) if args.all else (args.variants or ["sf16", "t3254", "w10", "F"])
    build(names, args.out, args.jobs, args.arch, not args.engines_only)


if __name__ == "__main__":
    main()
