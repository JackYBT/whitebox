"""Label FENs with official Stockfish 19 static eval (black box, UCI 'eval'), reproducing Gemini's corpus_sf19.bin
columns used by the fitter: [2]=raw nnue (stm), [3]=final eval (stm), [4]=bucket, [8]=flip valid, [12]=final eval of the
side-flipped position (its stm). Final eval follows sf19_tool's sf19_final_from_parts (complexity, material, rule50).
usage: label_sf19.py IN.fens OUT.bin [workers=4]"""
import os, re, subprocess, sys, threading
import numpy as np
import chess
SF19 = os.environ["SF19_ENGINE"]
VAL = {chess.KNIGHT: 781, chess.BISHOP: 825, chess.ROOK: 1276, chess.QUEEN: 2538}
RE_ROW = re.compile(r"\|\s*(\d)\s*\|\s*([+-])\s*([\d.]+)\s*\|\s*([+-])\s*([\d.]+)\s*\|\s*([+-])\s*([\d.]+)\s*\|\s*<-- this bucket")
RE_RAW = re.compile(r"NNUE evaluation\s+([+-]?\d+) \(side to move, internal units\)")

def final(board, raw, psqt_w, pos_w, tot_w):
    stm_sign = 1 if board.turn == chess.WHITE else -1
    tot_stm = stm_sign * tot_w
    if abs(tot_w) >= 0.05 and raw != 0 and (raw > 0) == (tot_stm > 0):
        k = raw / tot_stm
    else:
        k = 300.0
    complexity = int(round(abs(psqt_w - pos_w) * k))
    nnue = raw
    nnue -= int(nnue * complexity / 18236) if nnue >= 0 else -int(-nnue * complexity / 18236)
    material = 534 * len(board.pieces(chess.PAWN, True) | board.pieces(chess.PAWN, False)) + sum(
        VAL[p] * len(board.pieces(p, c)) for p in VAL for c in (True, False))
    add = nnue * material / 91000
    v = nnue + (int(add) if add >= 0 else -int(-add))
    r = v * board.halfmove_clock / 199
    v -= int(r) if r >= 0 else -int(-r)
    return v

def worker(fens, idxs, out):
    p = subprocess.Popen([SF19], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
    p.stdin.write("uci\nsetoption name Threads value 1\nisready\n"); p.stdin.flush()
    while p.stdout.readline().strip() != "readyok": pass
    def ev(fen):
        p.stdin.write(f"position fen {fen}\neval\nisready\n"); p.stdin.flush()
        raw = row = None
        while True:
            l = p.stdout.readline()
            if l.strip() == "readyok": break
            m = RE_ROW.search(l)
            if m: row = m
            m = RE_RAW.search(l)
            if m: raw = int(m.group(1))
        if raw is None or row is None: return None
        sg = lambda s, x: float(x) if s == "+" else -float(x)
        return raw, int(row.group(1)), sg(row.group(2), row.group(3)), sg(row.group(4), row.group(5)), sg(row.group(6), row.group(7))
    for i in idxs:
        b = chess.Board(fens[i])
        r = np.zeros(16, dtype=np.int32); r[4] = -1
        if not b.is_check():
            e = ev(fens[i])
            if e:
                raw, bk, ps, po, tot = e
                r[2], r[3], r[4] = raw, final(b, raw, ps, po, tot), bk
                f = b.copy(); f.turn = not f.turn; f.ep_square = None
                if not f.is_check() and f.is_valid():
                    e2 = ev(f.fen())
                    if e2:
                        r[8] = 1; r[11] = e2[0]; r[12] = final(f, e2[0], e2[2], e2[3], e2[4])
        out[i] = r
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()

if __name__ == "__main__":
    fens = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    out = np.zeros((len(fens), 16), dtype=np.int32)
    th = [threading.Thread(target=worker, args=(fens, range(k, len(fens), nw), out)) for k in range(nw)]
    for t in th: t.start()
    for t in th: t.join()
    out.tofile(sys.argv[2])
    print(f"labelled {len(fens)} valid={int((out[:,4]>=0).sum())} flip_valid={int(out[:,8].sum())}")
