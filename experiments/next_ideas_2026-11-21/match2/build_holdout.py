# -*- coding: utf-8 -*-
"""match2 第一步：已知身分的對照集（留出盤）。

從訓練庫 HD 0、1 的盤逐盤以機率 3% 抽「評估留出盤」(split=1)，再獨立以 3% 抽「訓練留出盤」(split=0，只用來訓練重排器/權重，不拿來報辨認率)。
兩批留出盤都從輪廓中扣除（輪廓 P' = P - 留出盤的記號），所以每個留出盤的身分已知（該盤所屬玩家與執色），
且該玩家的輪廓不含這些盤（與真實情形一致：對手的這一盤不在庫內）。
同時重算扣除後的輪廓統計（盤數、平均手數、手數標準差、本人最後一手比例、讓一子比例）。
輸出 data/：hold.pkl（留出盤表）、G_H_<族>.npz（留出盤的記號矩陣，欄位對齊舊 P_<族>）、profstat.pkl（扣除後輪廓統計）。
不修改任何既有檔案；只用 CPU 單一行程。
用法：python -u build_holdout.py
"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD = PROJECT / "experiments" / "train_overlap_2026-11-17"
OPP = PROJECT / "experiments" / "next_ideas_2026-11-21" / "opp_match"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OLD))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import pandas as pd
from scipy import sparse

import build_profiles as bp
from src.config import CACHE_DIR

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def main():
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["player_id", "rank_id", "color", "n_moves"]]
    hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
    M, C, lens, last = bp.extract_train()
    tc = meta.color.values.astype(np.int8)
    tabs = pd.read_pickle(OLD / "data" / "tables.pkl")
    prof = tabs["prof"]
    key = meta.player_id.values + "|" + meta.color.astype(str).values
    keys, prow = np.unique(key, return_inverse=True)
    assert (keys == prof.key.values).all()
    ok = hd <= 1
    rng = np.random.default_rng(20261121)
    u = rng.random(len(meta))
    split = np.full(len(meta), -1, np.int8)
    split[ok & (u < 0.03)] = 1            # 評估留出盤
    split[ok & (u >= 0.03) & (u < 0.06)] = 0   # 訓練留出盤
    gid = np.flatnonzero(split >= 0)
    log(f"留出盤：評估 {int((split == 1).sum()):,}、訓練 {int((split == 0).sum()):,}")
    H = pd.DataFrame(dict(gid=gid, prow=prow[gid], color=tc[gid], split=split[gid], rank_id=meta.rank_id.values[gid],
                          player_id=meta.player_id.values[gid], n_moves=lens[gid], last_own=(last[gid] == tc[gid]).astype(np.int8),
                          hd=hd[gid]))
    # 扣除後輪廓統計
    keep = ok & (split < 0)
    g_keep = np.flatnonzero(keep)
    A = sparse.csr_matrix((np.ones(len(g_keep)), (prow[g_keep], g_keep)), shape=(len(keys), len(meta)))
    S = np.stack([lens / 100, (lens / 100) ** 2, (last == tc).astype(np.float64), (hd == 1).astype(np.float64)], 1)
    cnt = np.asarray(A.sum(1)).ravel()
    agg = (A @ S) / np.maximum(cnt, 1)[:, None]
    ps = pd.DataFrame(dict(n=cnt, len_mean=agg[:, 0], len_std=np.sqrt(np.maximum(agg[:, 1] - agg[:, 0] ** 2, 0)), last_own=agg[:, 2], hd1=agg[:, 3],
                           color=prof.color.values, rank_id=prof.rank_id.values))
    pd.to_pickle(dict(H=H, ps=ps), DATA / "hold.pkl")
    log(f"扣除後輪廓：n==0 的輪廓 {int((cnt == 0).sum())} 個、n>=1 {int((cnt >= 1).sum())} 個；原 prof.n==0 {int((prof.n == 0).sum())}")
    # 留出盤記號
    for fam in bp.FAMILIES:
        u_ = np.load(OPP / "data" / f"vocab_{fam}.npy")
        r_, c_ = bp.tokens(M[gid], C[gid], tc[gid], fam)
        j = np.searchsorted(u_, c_)
        jc = np.minimum(j, len(u_) - 1)
        assert (u_[jc] == c_).all(), fam
        G = sparse.csr_matrix((np.ones(len(c_), np.float32), (r_.astype(np.int32), jc.astype(np.int32))), shape=(len(gid), len(u_)))
        G.sum_duplicates()
        sparse.save_npz(DATA / f"G_H_{fam}.npz", G)
        log(f"{fam}：留出盤記號 {G.nnz:,}")
    log("完成")


if __name__ == "__main__":
    main()
