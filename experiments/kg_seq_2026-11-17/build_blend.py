# -*- coding: utf-8 -*-
"""題目層混合：quad_b、LightGBM、小型全連接網路三者的機率取幾何平均，輸出各折的混合機率（只用 CPU）。

前置（build_blend.sh 會依序做）：
  katago_stack.py fit  --mode quad_b --dump-val <val.npz>      → 驗證題 C、X（含 10,000 題）與 quad_b 參數檔
  katago_stack.py apply --dump-test <dir>                       → 各折測試題 C、X，以及 quad_b 的 probs_f{K}_kg.npz
本程式：
  tau-curve  在驗證題上用玩家兩半交叉（5 次）產生混合的留出機率，列出決策前軟化 τ 的分數曲線
  build      三個成員各用全部 10,000 題擬合（LightGBM 3 個抽樣種子、全連接網路 5 個種子取平均），
             對每折的測試題特徵預測後與 quad_b 的機率取幾何平均，寫成 probs_f{K}_blend.npz（格式同 probs_f{K}_kg.npz）
用法：
  python experiments/kg_seq_2026-11-17/build_blend.py tau-curve --val <val.npz>
  python experiments/kg_seq_2026-11-17/build_blend.py build --val <val.npz> --test-dir <dir> --quadb-dir <dir> --out-dir <dir>
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

import lightgbm as lgb
import numpy as np
import torch

from layer_blend import geo, mlp_fit_predict, soft
from katago_stack import clustered_diff, fit_add, player_splits
from src.metric import GAIN, decide_expected

T0 = time.time()
GBM = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8,
           learning_rate=0.05, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5, lambda_l2=10.0)
GBM_ROUNDS = 150


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def feats(C, X, sizes):
    return np.concatenate([C, X, np.asarray(sizes)[:, None]], 1)


def fit_members(F, y, seeds_gbm=(0, 1, 2), seeds_mlp=(0, 1, 2, 3, 4)):
    """回傳 predict(F_new) → (gbm 機率, mlp 機率)。"""
    models = [lgb.train(dict(GBM, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(F, y),
                        num_boost_round=GBM_ROUNDS) for s in seeds_gbm]

    def predict(Fn):
        pg = np.mean([m.predict(Fn) for m in models], 0)
        pm = np.mean([mlp_fit_predict(F, y, Fn, seed=s) for s in seeds_mlp], 0)
        return pg, pm

    return predict


def tau_curve(args):
    d = np.load(args.val, allow_pickle=True)
    C, X, y, pid, sizes = d["C"], d["X"], d["y"], d["pid"].astype(str), d["sizes"]
    F = feats(C, X, sizes)
    splits = player_splits(pid, 5)
    Pq = [np.zeros_like(C) for _ in splits]
    Pg = [np.zeros_like(C) for _ in splits]
    Pm = [np.zeros_like(C) for _ in splits]
    for r, halves in enumerate(splits):
        for tr, ev in halves:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Pq[r][ev] = fit_add(C[tr], (X[tr] - mu) / sd, y[tr], "quad_b", args.l2)(C[ev], (X[ev] - mu) / sd)
            Pg[r][ev] = lgb.train(GBM, lgb.Dataset(F[tr], y[tr]), num_boost_round=GBM_ROUNDS).predict(F[ev])
            Pm[r][ev] = mlp_fit_predict(F[tr], y[tr], F[ev], seed=r)
        log(f"重複 {r + 1}/5 完成")
    Pb = [geo([a, b, c]) for a, b, c in zip(Pq, Pg, Pm)]
    taus = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
    lines = [f"驗證題 {len(y):,} 題，玩家兩半交叉 5 次；混合 = quad_b、LightGBM、全連接網路的幾何平均"]
    base = None
    for name, Pl in (("quad_b", Pq), ("混合", Pb)):
        for tau in taus:
            g = np.mean([GAIN[decide_expected(soft(P, tau)), y] for P in Pl], 0)
            if base is None:
                base = g
            m, se = clustered_diff(g - base, pid)
            lines.append(f"  {name:6s} τ={tau:<4}：{g.mean():.4f}（對 quad_b τ=0.3 {m:+.4f} ± {se:.4f}）")
    print("\n".join(lines))
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(args):
    d = np.load(args.val, allow_pickle=True)
    C, X, y, sizes = d["C"], d["X"], d["y"], d["sizes"]
    predict = fit_members(feats(C, X, sizes), y)
    log(f"三個成員擬合完成（驗證題 {len(y):,} 題、{X.shape[1]} 維）")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        t = np.load(Path(args.test_dir) / f"test_probs_f{k}.npz", allow_pickle=True)
        q = np.load(Path(args.quadb_dir) / f"probs_f{k}_kg.npz")
        qids = t["qids"].astype(str)
        assert (qids == q["qids"].astype(str)).all(), f"fold {k} 的題號順序與 quad_b 輸出不同"
        pg, pm = predict(feats(t["C"], t["X"], t["sizes"]))
        P = geo([q["probs"].astype(np.float64), pg, pm])
        np.savez(out / f"probs_f{k}_blend.npz", qids=qids, probs=P, calibrated=True, katago=True)
        a, b = decide_expected(q["probs"]), decide_expected(P)
        log(f"fold {k}：{len(qids)} 題，混合與 quad_b 的決策不同 {int((a != b).sum())} 題")
    log(f"寫出 {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tau-curve")
    p.add_argument("--val", required=True)
    p.add_argument("--l2", type=float, default=0.01)
    p.add_argument("--out", default=str(HERE / "tau_curve_blend.txt"))
    p = sub.add_parser("build")
    p.add_argument("--val", required=True)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--quadb-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    {"tau-curve": tau_curve, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
