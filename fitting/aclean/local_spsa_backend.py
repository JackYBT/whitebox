"""Local, serial match adapter for the original SPSA update equations."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(ROOT / "tools"))
import chess
from build import limits


class Completed:
    def __init__(self, value: dict) -> None:
        self.value = value

    def get(self, timeout: float = 0) -> dict:
        return self.value


class LocalMatch:
    def spawn(self, task: dict) -> Completed:
        limits()
        binaries = Path(os.environ.get("SPSA_BIN", str(ROOT / "build/bin"))).resolve()
        engine = binaries / task.get("eng", "tune")
        if not engine.is_file() or not (binaries / "fastchess").is_file():
            raise FileNotFoundError("Build tune and Fastchess first: python3 tools/build.py tune")
        with tempfile.TemporaryDirectory(prefix="engine-spsa-") as directory:
            work = Path(directory)
            book = work / "book.epd"
            book.write_text("\n".join(chess.Board(fen).epd(hmvc=chess.Board(fen).halfmove_clock, fmvn=chess.Board(fen).fullmove_number) for fen in task["fens"]) + "\n")
            cmd = [str(binaries / "fastchess")]
            for name, values in (("A", task["plus"]), ("B", task["minus"])):
                cmd += ["-engine", "cmd=" + str(engine), "name=" + name]
                cmd += ["option." + key + "=" + str(value) for key, value in values.items()]
            cmd += ["-each", "tc=" + task["tc"], "option.Threads=1", "option.Hash=16", "option.Use NNUE=false", "-rounds", str(len(task["fens"])), "-games", "2", "-concurrency", "1", "-openings", "file=" + str(book), "format=epd", "order=sequential", "-pgnout", "file=" + str(work / "games.pgn"), "-autosaveinterval", "0", "-srand", str(task["srand"])]
            result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=3600)
            text = (work / "games.pgn").read_text() if (work / "games.pgn").exists() else ""
            w = d = l = 0
            for chunk in text.split("[Event ")[1:]:
                headers = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', chunk, re.M))
                score = {"1-0": 1., "0-1": 0., "1/2-1/2": 0.5}[headers["Result"]]
                if headers["White"] != "A":
                    score = 1 - score
                w += score == 1
                d += score == 0.5
                l += score == 0
            if result.returncode or w + d + l != 2 * len(task["fens"]):
                raise RuntimeError("SPSA match did not complete")
            return Completed({"n": w + d + l, "W": w, "D": d, "L": l, "rc": 0, "sha_a": hashlib.sha256(engine.read_bytes()).hexdigest()})


play = LocalMatch()
