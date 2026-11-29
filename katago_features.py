"""KataGo 人類棋風模型（human SL，b18c384nbt-humanv0）特徵。

每盤棋每隔 stride 手取一個局面（雙方的手都取），用多個棋力設定（humanSLProfile）各評估一次，
記錄「實際下的那一手」在該設定下的 log 機率。KataGo 以 analysis 模式執行，maxVisits = 1，
只取神經網路的原始 policy，不做搜尋（官方說明：1 visit 的原始 policy 最接近該棋力的人類）。

資料沒有貼目與規則，假設為韓國規則、貼 6.5 目。

輸出 npz：
  gids 或 keys (G,)、offsets (G+1,)：第 g 盤的局面在 [offsets[g], offsets[g+1])
  turn (N,)：手數（0 起算，該局面接著下 moves[turn]）；color (N,)：下這手的一方（0 黑、1 白）
  logp (N, P)：實際那一手的 log 機率；top (N, P)：該設定下最可能那一手的 log 機率
  ent (N, P)：policy 的熵；profiles (P,)
每 chunk 盤存一次暫存檔，中斷後重跑同一指令會從未完成的 chunk 接續。

用法：
  python katago_features.py val --val-fold 0 --per-cell 15     # 先導：每個（等級, 盤數）取 15 題，共 600 題
  python katago_features.py val --val-fold 0 --limit 200       # 測速度
  python katago_features.py sgf --questions <題目檔.csv ...> --out <輸出.npz>
"""
import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BOARD, DATA_ROOT, PASS, RUNS_DIR
from src.data import MoveCache, read_questions
from src.go import parse_sgf

# KataGo 執行檔：可用環境變數 KATAGO_EXE 指定（Linux 版檔名沒有 .exe）
KATAGO = Path(os.environ.get("KATAGO_EXE") or DATA_ROOT / "katago" / "opencl" / ("katago.exe" if os.name == "nt" else "katago"))
MODEL = DATA_ROOT / "katago" / "models" / "b18c384nbt-humanv0.bin.gz"
CFG = Path(__file__).resolve().parent / "katago_human.cfg"
OUT_DIR = RUNS_DIR / "katago"
# RTX 5060 Laptop + OpenCL 約每秒 450 次評估（一個局面 × 一個設定算一次），因此只取 8 個設定
PROFILES = ["rank_10k", "rank_5k", "rank_2k", "rank_1d", "rank_3d", "rank_5d", "rank_7d", "rank_9d"]
RULES, KOMI = "korean", 6.5


def kata_moves(moves, colors):
    return [["B" if c == 0 else "W", "pass" if m == PASS else f"({m % BOARD},{m // BOARD})"]
            for m, c in zip(moves.tolist(), colors.tolist())]


class Engine:
    """KataGo analysis 子行程。query 由背景執行緒寫入，主執行緒讀結果；同時在途的 query 數有上限。"""

    def __init__(self, threads, log_path):
        log_dir = DATA_ROOT / "katago" / "logs" / "analysis"
        log_dir.mkdir(parents=True, exist_ok=True)  # KataGo 只建最後一層資料夾，上層不存在時會啟動失敗
        cmd = [str(KATAGO), "analysis", "-config", str(CFG), "-model", str(MODEL),
               "-override-config", f"numAnalysisThreads={threads},nnMaxBatchSize={threads},"
               f"logDir={log_dir.as_posix()}"]
        self.log = open(log_path, "a", encoding="utf-8")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, encoding="utf-8", bufsize=1)

    def run(self, queries, on_result, max_inflight=400):
        """queries：[(id, query dict, 預期結果數)]；每個結果呼叫 on_result(id, response)。"""
        sem = threading.Semaphore(max_inflight)
        remaining = {qid: n for qid, _, n in queries}
        err = []

        def writer():
            try:
                for qid, q, _ in queries:
                    sem.acquire()
                    self.p.stdin.write(json.dumps(q, separators=(",", ":")) + "\n")
                    self.p.stdin.flush()
            except Exception as e:  # noqa: BLE001  KataGo 結束時寫入會失敗，交給主執行緒回報
                err.append(e)

        t = threading.Thread(target=writer, daemon=True)
        t.start()
        while remaining:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"KataGo 提早結束，尚有 {len(remaining)} 個 query 未完成；{err}\n"
                                   f"KataGo 錯誤輸出（{self.log.name} 最後幾行）：\n{self.stderr_tail()}")
            r = json.loads(line)
            if "error" in r:
                raise RuntimeError(f"KataGo 錯誤：{r}")
            if "warning" in r:
                print(f"  KataGo 警告：{r}", flush=True)
                continue
            qid = r["id"]
            on_result(qid, r)
            remaining[qid] -= 1
            if remaining[qid] == 0:
                del remaining[qid]
                sem.release()
        t.join()

    def stderr_tail(self, n=25):
        """KataGo 的錯誤輸出寫在 log 檔；提早結束時把最後幾行一起印出，方便判斷原因（例如找不到模型、缺 DLL）。"""
        try:
            self.p.wait(timeout=10)
            self.log.flush()
            with open(self.log.name, encoding="utf-8", errors="replace") as f:
                return "".join(f.readlines()[-n:]) + f"（KataGo 結束碼 {self.p.returncode}）"
        except Exception as e:  # noqa: BLE001  讀不到 log 時只回報原因
            return f"（無法讀取 log：{e}）"

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:  # KataGo 已結束時管線已斷，關閉會失敗，不影響後續
            pass
        self.p.wait(timeout=60)
        self.log.close()


def part_ok(part, n, P):
    """暫存檔可讀且形狀正確才算完成（寫到一半中斷的檔案會重算）。"""
    try:
        with np.load(part) as d:
            return all(d[k].shape == (n, P) for k in ("logp", "top", "ent"))
    except Exception:  # noqa: BLE001  損壞或不完整的檔案
        return False


def check_run_meta(part_dir, games, args):
    """同一輸出位置只接續相同設定與相同盤序的結果，避免沿用不相容的暫存檔。"""
    meta = {"profiles": list(args.profiles), "stride": args.stride, "offset": args.offset, "chunk": args.chunk,
            "n_games": len(games), "n_moves": [int(len(m)) for m, _ in games][:50]}
    path = part_dir / "run_meta.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != meta:
            raise SystemExit(f"{part_dir} 的暫存檔來自不同設定或不同盤，請換 --out 或刪除該資料夾後重跑")
    else:
        path.write_text(json.dumps(meta), encoding="utf-8")


def extract(games, keys, args, out_path):
    """games：[(moves, colors)]，keys：每盤的識別（gid 或 題號_盤號）。"""
    P = len(args.profiles)
    turns = [np.arange(args.offset, len(m), args.stride) for m, _ in games]
    offsets = np.zeros(len(games) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in turns], out=offsets[1:])
    part_dir = out_path.with_suffix("")
    part_dir.mkdir(parents=True, exist_ok=True)
    check_run_meta(part_dir, games, args)
    engine = Engine(args.threads, OUT_DIR / "katago_stderr.log")
    t0, done_pos = time.time(), 0
    try:
        for ci, a in enumerate(range(0, len(games), args.chunk)):
            part = part_dir / f"part{ci:04d}.npz"
            b = min(a + args.chunk, len(games))
            n = int(offsets[b] - offsets[a])
            if part.exists() and part_ok(part, n, P):
                continue
            logp = np.zeros((n, P), np.float32)
            top = np.zeros((n, P), np.float32)
            ent = np.zeros((n, P), np.float32)
            filled = np.zeros((n, P), bool)
            row0 = {}
            queries = []
            for g in range(a, b):
                moves, colors = games[g]
                row0[g] = offsets[g] - offsets[a]
                base = {"moves": kata_moves(moves, colors), "rules": RULES, "komi": KOMI,
                        "boardXSize": BOARD, "boardYSize": BOARD, "maxVisits": 1, "includePolicy": True,
                        "analyzeTurns": turns[g].tolist()}
                for pi, prof in enumerate(args.profiles):
                    q = dict(base, id=f"{g}:{pi}", overrideSettings={"humanSLProfile": prof})
                    queries.append((q["id"], q, len(turns[g])))

            def on_result(qid, r):
                g, pi = map(int, qid.split(":"))
                t = r["turnNumber"]
                row = row0[g] + (t - args.offset) // args.stride
                pol = np.asarray(r["policy"], np.float32)
                mv = int(games[g][0][t])
                legal = pol[pol > 0]
                logp[row, pi] = np.log(max(float(pol[mv]), 1e-6))
                top[row, pi] = np.log(float(legal.max()))
                ent[row, pi] = float(-(legal * np.log(legal)).sum())
                filled[row, pi] = True

            engine.run(queries, on_result)
            assert filled.all(), f"chunk {ci} 有 {(~filled).sum()} 個結果缺漏"
            tmp = part.with_name(part.stem + ".tmp.npz")  # 先寫暫存檔再原子替換，中斷時不會留下半個 part 檔
            np.savez(tmp, logp=logp.astype(np.float16), top=top.astype(np.float16), ent=ent.astype(np.float16))
            os.replace(tmp, part)
            done_pos += n
            el = time.time() - t0
            print(f"  chunk {ci}：第 {b:,}/{len(games):,} 盤，{done_pos:,} 局面 × {P} 設定，"
                  f"{el / 60:.1f} 分，{done_pos * P / el:.0f} 次評估/秒", flush=True)
    finally:
        engine.close()

    parts = [np.load(part_dir / f"part{ci:04d}.npz") for ci in range(len(range(0, len(games), args.chunk)))]
    turn = np.concatenate(turns)
    color = np.concatenate([games[g][1][t] for g, t in enumerate(turns)])
    np.savez(out_path, keys=np.asarray(keys, dtype=str) if not np.issubdtype(np.asarray(keys).dtype, np.integer) else np.asarray(keys), offsets=offsets, turn=turn, color=color,
             logp=np.concatenate([p["logp"] for p in parts]), top=np.concatenate([p["top"] for p in parts]),
             ent=np.concatenate([p["ent"] for p in parts]), profiles=np.asarray(args.profiles),
             stride=args.stride, offset=args.offset, question_ids=np.asarray(args.question_ids, dtype=str))
    print(f"寫出 {out_path}：{len(games):,} 盤、{len(turn):,} 局面", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("val", "sgf"):
        p = sub.add_parser(name)
        p.add_argument("--stride", type=int, default=5, help="每幾手取一個局面（奇數可讓雙方都取到）")
        p.add_argument("--offset", type=int, default=0)
        p.add_argument("--profiles", nargs="+", default=PROFILES)
        p.add_argument("--threads", type=int, default=128, help="KataGo 同時分析的局面數（也是 batch 上限）")
        p.add_argument("--chunk", type=int, default=500, help="每幾盤存一次暫存檔")
        p.add_argument("--out", default=None)
        if name == "val":
            p.add_argument("--val-fold", type=int, default=0)
            p.add_argument("--limit", type=int, default=0, help="只取前幾盤（測速度用）")
            p.add_argument("--per-cell", type=int, default=0, help="每個（等級, 盤數）只取幾題（先導實驗用）")
        else:
            p.add_argument("--questions", nargs="+", required=True)
    args = ap.parse_args()
    args.profiles = [p.strip() for p in args.profiles]  # 防止 Windows 行尾 \r 混進棋力設定名稱
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.cmd == "val":
        q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
        if args.per_cell:
            q = q.groupby(["rank_id", "num_games"], group_keys=False).apply(
                lambda d: d.sample(min(args.per_cell, len(d)), random_state=0))
        gids = np.unique(np.concatenate(q.gids.values))
        if args.limit:
            gids = gids[:args.limit]
        cache = MoveCache()
        games = [cache.game(int(g)) for g in gids]
        keys = gids
        args.question_ids = q.question_id.astype(str).values
        tag = (f"fold{args.val_fold}_val_s{args.stride}" + (f"_q{len(q)}" if args.per_cell else "")
               + (f"_n{args.limit}" if args.limit else ""))
    else:
        _, gdf = read_questions(args.questions)
        games = []
        for s in gdf.sgf.values:
            moves, colors, _ = parse_sgf(s)
            games.append((moves, colors))
        keys = (gdf.question_id.astype(str) + "_" + gdf.game_index.astype(str)).values
        args.question_ids = gdf.question_id.astype(str).unique()
        tag = Path(args.out).stem if args.out else "test"
    out_path = Path(args.out) if args.out else OUT_DIR / f"{tag}.npz"
    n_pos = sum(len(range(args.offset, len(m), args.stride)) for m, _ in games)
    print(f"{len(games):,} 盤、{n_pos:,} 局面 × {len(args.profiles)} 個棋力設定 = {n_pos * len(args.profiles):,} 次評估",
          flush=True)
    extract(games, keys, args, out_path)


if __name__ == "__main__":
    main()
