# -*- coding: utf-8 -*-
"""題目層混合：quad_b 加上不同參數的 LightGBM、torch 小型全連接網路，機率平均（只用 CPU）。

資料與評估同 layer_gbm.py（驗證題 10,000 × 174 維 + C；玩家兩半交叉 5 次；期望分數決策；τ = 0.5 與 1）。
每個成員先在同一批交叉切分上產生留出機率，再比較單獨與各種混合。
用法：python experiments/kg_seq_2026-11-17/layer_blend.py [--cache 路徑] [--tag 名稱]
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from tools_no_throttle import no_throttle

no_throttle()

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from katago_stack import clustered_diff, fit_add, player_splits
from src.config import RUNS_DIR
from src.metric import GAIN, decide_expected

T0 = time.time()
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def soft(P, tau):
    z = np.log(np.clip(P, 1e-12, None)) * tau
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def geo(Ps):
    z = np.mean([np.log(np.clip(P, 1e-12, None)) for P in Ps], 0)
    return soft(np.exp(z), 1.0)


def mlp_fit_predict(Ftr, ytr, Fev, seed, epochs=60, hidden=128, wd=1e-2, drop=0.3):
    torch.manual_seed(seed)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    xt = torch.tensor((Ftr - mu) / sd, dtype=torch.float32)
    xe = torch.tensor((Fev - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr)
    net = nn.Sequential(nn.Dropout(0.1), nn.Linear(xt.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=wd)
    steps = epochs * ((len(xt) + 255) // 256)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for a in range(0, len(xt), 256):
            b = perm[a:a + 256]
            loss = nn.functional.cross_entropy(net(xt[b]), yt[b], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(xe), 1).numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(PROJECT / "outputs" / "2026-11-17_v10t_決策溫度" / "v10_val_X_cache.npz"))
    ap.add_argument("--tag", default="v10feat")
    args = ap.parse_args()
    torch.set_num_threads(8)
    d = np.load(args.cache, allow_pickle=True)
    C, X = d["C"], d["X"]
    q = pd.concat([pd.read_pickle(RUNS_DIR / "split" / f"val_fold{k}_questions.pkl") for k in range(5)], ignore_index=True)
    assert (q.question_id.astype(str).values == d["qid"].astype(str)).all(), "快取與題目表順序不同"
    y, pid, sizes = q.rank_id.values, q.player_id.values, q.num_games.values
    splits = player_splits(pid, 5)
    F = np.concatenate([C, X, sizes[:, None]], 1)
    base = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8)
    members = {
        "gbm_a": ("lgb", dict(base, learning_rate=0.05, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5, lambda_l2=10.0), 150),
        "gbm_b": ("lgb", dict(base, learning_rate=0.03, num_leaves=4, min_data_in_leaf=60, feature_fraction=0.3, lambda_l2=20.0), 300),
        "gbm_c": ("lgb", dict(base, learning_rate=0.05, num_leaves=16, min_data_in_leaf=30, feature_fraction=0.5, lambda_l2=10.0), 100),
        "mlp": ("mlp", None, None),
    }
    P = {"quad_b": [np.zeros_like(C) for _ in splits]}
    for m in members:
        P[m] = [np.zeros_like(C) for _ in splits]
    for r, halves in enumerate(splits):
        for tr, ev in halves:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            P["quad_b"][r][ev] = fit_add(C[tr], (X[tr] - mu) / sd, y[tr], "quad_b", 0.01)(C[ev], (X[ev] - mu) / sd)
            for name, (kind, prm, nr) in members.items():
                if kind == "lgb":
                    P[name][r][ev] = lgb.train(prm, lgb.Dataset(F[tr], y[tr]), num_boost_round=nr).predict(F[ev])
                else:
                    P[name][r][ev] = mlp_fit_predict(F[tr], y[tr], F[ev], seed=r)
        out(f"[{time.time() - T0:5.0f}s] 重複 {r + 1}/5 完成")

    def score(Pl, tau):
        return np.mean([GAIN[decide_expected(soft(Pm, tau)), y] for Pm in Pl], 0)

    combos = {
        "quad_b": ["quad_b"], "gbm_a": ["gbm_a"], "gbm_b": ["gbm_b"], "gbm_c": ["gbm_c"], "mlp": ["mlp"],
        "quad_b+gbm_a": ["quad_b", "gbm_a"], "quad_b+gbm_b": ["quad_b", "gbm_b"], "quad_b+gbm_c": ["quad_b", "gbm_c"],
        "quad_b+mlp": ["quad_b", "mlp"], "quad_b+gbm_a+mlp": ["quad_b", "gbm_a", "mlp"],
        "quad_b+gbm_a+gbm_b+gbm_c": ["quad_b", "gbm_a", "gbm_b", "gbm_c"],
        "quad_b+gbm_a+gbm_b+mlp": ["quad_b", "gbm_a", "gbm_b", "mlp"],
        "全部": ["quad_b", "gbm_a", "gbm_b", "gbm_c", "mlp"],
    }
    out(f"特徵 {args.tag}（{X.shape[1]} 維）；10,000 題、玩家兩半交叉 5 次；機率取幾何平均後軟化")
    for tau in (1.0, 0.5):
        ref = None
        for name, mem in combos.items():
            Pl = [geo([P[m][r] for m in mem]) if len(mem) > 1 else P[mem[0]][r] for r in range(len(splits))]
            g = score(Pl, tau)
            if ref is None:
                ref = g
            dd = g - ref
            m_, se = clustered_diff(dd, pid)
            out(f"  τ={tau:<3} {name:28s} {g.mean():.4f}（對 quad_b {m_:+.4f} ± {se:.4f}）"
                + "  依盤數 " + " ".join(f"N{n} {dd[sizes == n].mean():+.4f}" for n in (5, 10, 15, 20)))
    (HERE / f"layer_blend_{args.tag}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
