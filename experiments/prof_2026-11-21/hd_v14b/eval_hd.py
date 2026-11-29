# -*- coding: utf-8 -*-
"""v14b（或 v16）加每題 HD 特徵的完整重測：玩家兩半交叉 5 次，三成員（quad_b、LightGBM 3 種子、MLP 5 種子）幾何平均。
與 next_ideas_2026-11-21/v16_build/eval_v16_local.py --multiseed 同協定（複本，不改原檔）；差別只有特徵變體與把每次重複的
留出機率存檔（oof_<base>_<變體>.npz），供 analyze_hd.py 計算成對差、各折、依盤數、位移敏感性。
變體（欄位來自 hd_feat.npz；signed = 乘上執色符號，白 +1、黑 -1）：
  real     不加（基準）
  ctrl     只加執色符號（對照：確認增益不是來自執色）
  a        讓先比例 1 維                                 （測試可用）
  b        讓先比例 + 帶符號讓先比例 2 維                  （測試可用）
  c        b + 每題 HD=1 盤數 3 維                        （測試可用）
  d3       讓先比例、HD>=2 比例、平均讓子數 / 9 共 3 維    （僅供對照：測試端 2 維恆為 0）
  d6       d3 + 各自的帶符號版本 共 6 維                  （僅供對照：測試端 4 維恆為 0）
用法：python -u eval_hd.py --base v14b --variants real a b --threads 4
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(PROJECT / "experiments" / "kg_seq_2026-11-17"))
sys.stdout.reconfigure(encoding="utf-8")
from tools_no_throttle import no_throttle

no_throttle()
import lightgbm as lgb
import numpy as np
import torch

from katago_stack import fit_add, player_splits
from layer_blend import geo, mlp_fit_predict

GBM = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8,
           learning_rate=0.05, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5, lambda_l2=10.0)
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:5.0f}s] {s}", flush=True)


def hd_block(H, variant):
    f1, f1s, cnt, f2, m, sg = (H[:, i] for i in range(6))
    cols = {"real": [], "ctrl": [sg], "a": [f1], "b": [f1, f1s], "c": [f1, f1s, cnt],
            "d3": [f1, f2, m], "d6": [f1, f2, m, f1s, f2 * sg, m * sg]}[variant]
    return np.stack(cols, 1) if cols else np.zeros((len(H), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["v14b", "v16"], default="v14b")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    GBM["num_threads"] = args.threads
    torch.set_num_threads(args.threads)
    d = np.load(str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz"), allow_pickle=True)
    C, X, y, pid, sizes = d["C"], d["X"], d["y"], d["pid"].astype(str), d["sizes"]
    qid = d["qid"].astype(str)
    if args.base == "v16":
        of = np.load(PROJECT / "experiments" / "next_ideas_2026-11-21" / "opp_match" / "data" / "opp_feat.npz")
        pos = {q: i for i, q in enumerate(of["val_qid"].astype(str))}
        X = np.concatenate([X, of["val_v1"][[pos[q] for q in qid]].astype(np.float64)], 1)
    h = np.load(HERE / "hd_feat.npz")
    assert (h["val_qid"].astype(str) == qid).all()
    H = h["val"]
    splits = player_splits(pid, 5)
    for v in args.variants:
        Xa = np.concatenate([X, hd_block(H, v)], 1)
        F = np.concatenate([C, Xa, sizes[:, None]], 1)
        Pb = []
        for r, halves in enumerate(splits):
            Pq, Pg, Pm = np.zeros_like(C), np.zeros_like(C), np.zeros_like(C)
            for tr, ev in halves:
                mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6
                Pq[ev] = fit_add(C[tr], (Xa[tr] - mu) / sd, y[tr], "quad_b", 0.01)(C[ev], (Xa[ev] - mu) / sd)
                Pg[ev] = np.mean([lgb.train(dict(GBM, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(F[tr], y[tr]),
                                            num_boost_round=150).predict(F[ev]) for s in (0, 1, 2)], 0)
                Pm[ev] = np.mean([mlp_fit_predict(F[tr], y[tr], F[ev], seed=s) for s in (0, 1, 2, 3, 4)], 0)
            Pb.append(geo([Pq, Pg, Pm]))
            log(f"{args.base}/{v}：重複 {r + 1}/5 完成")
        np.savez(HERE / f"oof_{args.base}_{v}{args.tag}.npz", P=np.stack(Pb), qid=qid)
        log(f"{args.base}/{v}：已存檔")


if __name__ == "__main__":
    main()
