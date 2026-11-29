# -*- coding: utf-8 -*-
"""筆電端：產生 id_model 伺服器任務包的資料子集（只做一次，只用 CPU）。

輸入（都在 <GO_DATA_ROOT>，本地）：cache\\{moves,colors,offsets}.npy、cache\\meta.pkl、cache\\hd_v11.npy、server_bundle\\index.npz（qgame、fold）、
  runs\\split\\val_fold*_questions.pkl、server_bundles\\id_model\\test_games.npz（測試題 10,000 盤的棋步，由 make_test_games.py 從官方 CSV 解析）。
輸出（--out，預設 <GO_DATA_ROOT>\\server_bundles\\id_model\\id_model_bundle\\data）：
  moves160.npy   (100 萬, 160) int16，前 160 手的落點（0..360、虛手 361），-1 填補
  colors160.npy  (100 萬, 160) int8，每手的執色（0 黑 1 白），-1 填補
  games.npz      每盤：player_idx（玩家編號 0..8006，pd.factorize 依出現順序）、rank_id、color（目標方執色）、hd（讓子數）、bad、qgame（驗證題用棋局）、
                 fold、n_moves、holdout（辨認準確率留出盤；每盤以 3% 機率留出、只從「非驗證題、HD<=1」的盤抽；每位玩家至少保留 1 盤訓練）
  players.npz    每位玩家：player_rank、player_id（原始雜湊字串）、n_total、n_train、n_hold、n_qgame
  val_q.pkl      10,000 題驗證題（5 折合併；question_id、num_games、color、rank_id、player_id、gids、fold、tidx（T 的玩家編號））
  test160.npz    測試題 10,000 盤：question_id、game_index、color（目標方執色）、moves (10000, 160)、colors、n_moves
  data_manifest 資訊由 build_bundle.py 另存 manifest.json
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.config import DATA_ROOT  # noqa: E402
ROOT = DATA_ROOT
L = 160
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "server_bundles" / "id_model" / "id_model_bundle" / "data"))
ap.add_argument("--holdout-frac", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=20261121)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)


meta = pd.read_pickle(ROOT / "cache" / "meta.pkl")
N = len(meta)
assert N == 1_000_000 and (meta.gid.values == np.arange(N)).all()
hd = np.load(ROOT / "cache" / "hd_v11.npy").astype(np.int8)
idx = np.load(ROOT / "server_bundle" / "index.npz")
assert (meta.rank_id.values == idx["rank_id"]).all() and (meta.color.values == idx["color"]).all()
qgame, fold = idx["qgame"].astype(bool), idx["fold"].astype(np.int8)
codes, uniq = pd.factorize(meta.player_id.values)  # pd.factorize 依出現順序的玩家編號
P = len(uniq)
player_rank = np.zeros(P, np.int8)
player_rank[codes] = meta.rank_id.values
assert (player_rank[codes] == meta.rank_id.values).all(), "同一位玩家出現不同等級"
log(f"玩家 {P} 位；HD 分布 {np.bincount(hd.astype(int))[:5].tolist()}...；驗證題棋局 {int(qgame.sum()):,}")

# ---- 棋步陣列（前 160 手）
off = np.load(ROOT / "cache" / "offsets.npy")
mv = np.load(ROOT / "cache" / "moves.npy", mmap_mode="r")
cl = np.load(ROOT / "cache" / "colors.npy", mmap_mode="r")
lens = np.diff(off)
M = np.full((N, L), -1, np.int16)
Cc = np.full((N, L), -1, np.int8)
for s in range(0, N, 100_000):
    e = min(N, s + 100_000)
    j = np.arange(L)[None, :]
    ok = j < lens[s:e, None]
    ii = np.where(ok, off[s:e, None] + j, 0)
    M[s:e] = np.where(ok, mv[ii], -1)
    Cc[s:e] = np.where(ok, cl[ii], -1)
assert M.max() <= 361 and Cc.max() <= 1 and (M[:, :100] >= 0).all(), "棋步或執色超出預期範圍"
np.save(out / "moves160.npy", M)
np.save(out / "colors160.npy", Cc)
log(f"棋步陣列已存（每盤前 {L} 手；不足者填 -1；長度中位數 {int(np.median(lens))}、最短 {int(lens.min())}）")

# ---- 留出盤
usable = (hd <= 1) & (meta.bad.values == 0)
rng = np.random.default_rng(args.seed)
holdout = usable & ~qgame & (rng.random(N) < args.holdout_frac)
train_mask = usable & ~qgame & ~holdout
n_train = np.bincount(codes[train_mask], minlength=P)
fixed = 0
for p_ in np.flatnonzero((n_train == 0) & (np.bincount(codes[holdout], minlength=P) > 0)):  # 每位玩家至少保留 1 盤訓練
    g_ = np.flatnonzero(holdout & (codes == p_))[0]
    holdout[g_] = False
    fixed += 1
train_mask = usable & ~qgame & ~holdout
n_train = np.bincount(codes[train_mask], minlength=P)
n_hold = np.bincount(codes[holdout], minlength=P)
n_total = np.bincount(codes, minlength=P)
n_q = np.bincount(codes[qgame], minlength=P)
log(f"訓練盤 {int(train_mask.sum()):,}、留出盤 {int(holdout.sum()):,}、驗證題棋局 {int(qgame.sum()):,}（其中 HD<=1 {int((qgame & usable).sum()):,}）、"
    f"HD>=2 或壞盤 {int((~usable).sum()):,}；為保留訓練盤取消留出 {fixed} 盤；沒有任何訓練盤的玩家 {int((n_train == 0).sum())} 位（全部棋局在驗證題或 HD>=2）")
log(f"每位玩家訓練盤數：中位數 {int(np.median(n_train))}、平均 {n_train.mean():.1f}、最大 {int(n_train.max())}；訓練盤 <=10 的玩家 {int((n_train <= 10).sum())} 位")
np.savez(out / "games.npz", player_idx=codes.astype(np.int32), rank_id=meta.rank_id.values.astype(np.int8), color=meta.color.values.astype(np.int8),
         hd=hd, bad=meta.bad.values.astype(np.int8), qgame=qgame, fold=fold, n_moves=meta.n_moves.values.astype(np.int16), holdout=holdout)
np.savez(out / "players.npz", player_rank=player_rank, player_id=np.asarray(uniq, dtype="U16"), n_total=n_total.astype(np.int32),
         n_train=n_train.astype(np.int32), n_hold=n_hold.astype(np.int32), n_qgame=n_q.astype(np.int32))

# ---- 驗證題
qs = []
for k in range(5):
    q = pd.read_pickle(ROOT / "runs" / "split" / f"val_fold{k}_questions.pkl").copy()
    q["fold"] = k
    qs.append(q)
q = pd.concat(qs, ignore_index=True)
allg = np.concatenate([np.asarray(g) for g in q.gids.values])
assert set(allg.tolist()) == set(np.flatnonzero(qgame).tolist()), "驗證題棋局與 index.npz 的 qgame 不一致"
pid_to_idx = {s: i for i, s in enumerate(uniq)}
q["tidx"] = q.player_id.map(pid_to_idx).astype(np.int32)
for g, t in zip(q.gids.values, q.tidx.values):
    assert (codes[np.asarray(g)] == t).all(), "驗證題中有棋局的標籤玩家不是該題的目標玩家"
q[["question_id", "num_games", "color", "rank_id", "player_id", "gids", "fold", "tidx"]].to_pickle(out / "val_q.pkl")
log(f"驗證題 {len(q)} 題（每題的所有棋局標籤玩家都是該題 T）；折分布 {np.bincount(q.fold).tolist()}")

# ---- 測試題
src = ROOT / "server_bundles" / "id_model" / "test_games.npz"  # 由同資料夾的 make_test_games.py 產生
t = np.load(src)
n = len(t["color"])
tm = np.full((n, L), -1, np.int16)
tcl = np.full((n, L), -1, np.int8)
to = t["offsets"]
tl = np.diff(to)
for i in range(n):
    k = min(L, int(tl[i]))
    tm[i, :k] = t["moves"][to[i]:to[i] + k]
    tcl[i, :k] = t["colors"][to[i]:to[i] + k]
assert tm.max() <= 361 and tcl.max() <= 1
np.savez(out / "test160.npz", question_id=t["question_id"].astype("U32"), game_index=t["game_index"].astype(np.int32), color=t["color"].astype(np.int8),
         moves=tm, colors=tcl, n_moves=tl.astype(np.int16))
log(f"測試題 {len(set(t['question_id'].tolist()))} 題、{n:,} 盤；長度最短 {int(tl.min())}、中位數 {int(np.median(tl))}；不足 {L} 手的盤 {int((tl < L).sum())}")
log("完成：" + str(out))
