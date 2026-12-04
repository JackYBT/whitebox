"""Extract ~400,000 diverse, tactically quiet, in-distribution positions from prior T3254 clock games.

Strictly uses ONLY prior completed T3254 PGN archives under work/ (already excluded from our fresh test book).
Never reads locked.tsv or locked.npz. Splits cleanly by game_id (85% train / 15% val).
"""
from __future__ import annotations

import gzip
import hashlib
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

WORK = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("training-inputs")
OUT_DIR = Path(__file__).resolve().parent

PGN_ROOTS = [
    WORK / "combine-gemini-sf16/games",
    WORK / "tempo-history-sf16/games",
    WORK / "phase-scale-sf16/games",
    WORK / "prune-sf16/games",
    WORK / "fast-rescue-sf16/games",
    WORK / "big-errors-sf16/games",
    WORK / "critical-band-sf16/games",
]

RE_HDR = re.compile(r'^\[(\w+) "([^"]*)"\]', re.M)
RE_COMMENT = re.compile(r'\{[^}]*\}')
RE_MOVENUM = re.compile(r'\d+\.+')


def parse_file(args: tuple[str, int, int]) -> list[tuple[str, int, float, int, int, int, int]]:
    """Return list of (fen, game_hash, result_w, ply, super_quiet, u, queens)."""
    fpath, max_per_game, seed = args
    rng = random.Random(seed)
    try:
        raw = gzip.open(fpath, "rt", errors="replace").read()
    except Exception:
        return []
    out = []
    for g_idx, chunk in enumerate(raw.split("[Event ")[1:]):
        hdrs = dict(RE_HDR.findall(chunk))
        res_s = hdrs.get("Result", "")
        if res_s == "1-0":
            res_w = 1.0
        elif res_s == "0-1":
            res_w = 0.0
        elif res_s == "1/2-1/2":
            res_w = 0.5
        else:
            continue
        fen0 = hdrs.get("FEN")
        if not fen0:
            continue
        parts = chunk.split("\n\n", 1)
        if len(parts) < 2:
            continue
        body = RE_COMMENT.sub(" ", parts[1])
        body = RE_MOVENUM.sub(" ", body)
        tokens = body.split()
        try:
            board = chess.Board(fen0)
        except Exception:
            continue

        ghash = int(hashlib.blake2b(f"{fpath}:{g_idx}".encode(), digest_size=4).hexdigest(), 16)
        cands = []
        prev_quiet = False
        ply = 0
        for tok in tokens:
            if tok in ("1-0", "0-1", "1/2-1/2", "*"):
                break
            try:
                mv = board.parse_san(tok)
            except Exception:
                break
            in_chk = board.is_check()
            is_cap = board.is_capture(mv)
            is_promo = mv.promotion is not None
            cur_quiet = (not in_chk) and (not is_cap) and (not is_promo)
            if ply >= 2 and cur_quiet:
                # Count non-pawn material units u and queens
                u = (
                    len(board.pieces(chess.KNIGHT, chess.WHITE))
                    + len(board.pieces(chess.KNIGHT, chess.BLACK))
                    + len(board.pieces(chess.BISHOP, chess.WHITE))
                    + len(board.pieces(chess.BISHOP, chess.BLACK))
                    + 2 * (len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK)))
                    + 4 * (len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK)))
                )
                q = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
                # Drop completely trivial bare kings / tablebase <= 4 total pieces
                if bin(board.occupied).count("1") >= 5:
                    cands.append((board.fen(), ghash, res_w, ply, 1 if prev_quiet else 0, min(u, 24), q))
            board.push(mv)
            prev_quiet = cur_quiet
            ply += 1

        if not cands:
            continue
        # Stratify by phase bucket within game: pick up to max_per_game diverse plies
        if len(cands) > max_per_game:
            # Prefer super_quiet and spread evenly across game plies
            step = len(cands) / max_per_game
            chosen = []
            for k in range(max_per_game):
                lo = int(k * step)
                hi = max(lo + 1, int((k + 1) * step))
                sub = cands[lo:hi]
                sq = [c for c in sub if c[4] == 1]
                chosen.append(rng.choice(sq if sq else sub))
            cands = chosen
        out.extend(cands)
    return out


def main() -> None:
    target_n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    all_files = []
    for root in PGN_ROOTS:
        if root.exists():
            all_files.extend(sorted(str(p) for p in root.rglob("*.pgn.gz")))
    rng = random.Random(2026120399)
    rng.shuffle(all_files)
    # Use a diverse subset of files sufficient to exceed target_n comfortably
    use_files = all_files[:1400]
    print(f"Found {len(all_files)} pgn.gz files; sampling from {len(use_files)} files (target={target_n})...", flush=True)

    tasks = [(f, 8, 10000 + i) for i, f in enumerate(use_files)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for part in ex.map(parse_file, tasks, chunksize=8):
            rows.extend(part)

    print(f"Raw extracted quiet positions: {len(rows)}", flush=True)
    # Deduplicate by board + side-to-move + castling + ep
    seen = set()
    uniq = []
    rng.shuffle(rows)
    for r in rows:
        key = " ".join(r[0].split()[:4])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
        if len(uniq) >= target_n:
            break

    fens_path = OUT_DIR / "corpus.fens"
    meta_path = OUT_DIR / "corpus_meta.tsv"
    with fens_path.open("w") as ff, meta_path.open("w") as mf:
        mf.write("idx\tgame_hash\tis_val\tresult_w\tply\tsuper_quiet\tu\tqueens\n")
        n_val = 0
        u_bins = [0, 0, 0, 0]
        for idx, (fen, ghash, res_w, ply, sq, u, q) in enumerate(uniq):
            is_val = 1 if (ghash % 20) < 3 else 0  # 15% strictly disjoint by game_id
            n_val += is_val
            if u <= 4:
                u_bins[0] += 1
            elif u <= 11:
                u_bins[1] += 1
            elif u <= 17:
                u_bins[2] += 1
            else:
                u_bins[3] += 1
            ff.write(fen + "\n")
            mf.write(f"{idx}\t{ghash}\t{is_val}\t{res_w:.1f}\t{ply}\t{sq}\t{u}\t{q}\n")
    print(
        f"Saved {len(uniq)} unique quiet positions (train={len(uniq)-n_val}, val={n_val}, "
        f"u_bins[0-4,5-11,12-17,18+]={u_bins})",
        flush=True,
    )


if __name__ == "__main__":
    main()
