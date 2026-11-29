# -*- coding: utf-8 -*-
"""（matcher_m3 複本，只多一個來源 m3；其餘與 v17_build\\build_v17.py 相同）
v17 題目層混合：v13b 的 222 維 + 對手在庫特徵（可選 match2 的 m2vs、T1 的 t1v1，或兩者同時），重新擬合 quad_b、LightGBM（3 種子）、
MLP（5 種子），各折測試題機率取幾何平均，寫成 probs_f{K}_blend.npz（格式同 v16_build\\build_v16.py 的輸出）。

與 build_v16.py 相同的流程與同一組成員擬合函式（import kg_seq 的 build_blend.fit_members / feats，不修改原檔），差別只有特徵來源可選：
  --feats          0 個以上的 "來源:鍵"，來源 t1 = opp_match\\data\\opp_feat.npz（鍵 v1）、m2 = match2\\data\\opp_feat_m2.npz（鍵 m2vs 或 m2v1）。
                   不給 = 不接新特徵（real，迴歸檢查用，必須逐位元重現 v13b 的混合機率）。
                   順序即接在 222 維後面的順序；例：--feats m2:m2vs、--feats t1:v1 m2:m2vs。
題號對齊：驗證題以 val_dump 的 qid 對特徵檔的 val_qid；測試題以各折 test_probs_f{K}.npz 的 qids 對特徵檔的 test_qid。
用法：python -u build_v17.py --feats m3:m3vs --out-dir <資料夾>
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[3]
KS = PROJECT / "experiments" / "kg_seq_2026-11-17"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(KS))
from tools_no_throttle import no_throttle

no_throttle()
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from scipy.special import softmax

from build_blend import feats, fit_members  # 不執行 main
from katago_stack import fit_layer, layer_logits
from layer_blend import geo
from src.metric import decide_expected

V13B = (DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合")
NXT = PROJECT / "experiments" / "next_ideas_2026-11-21"
SRC = {"t1": NXT / "opp_match" / "data" / "opp_feat.npz", "m2": NXT / "match2" / "data" / "opp_feat_m2.npz",
       "m3": PROJECT / "experiments" / "next_ideas_2026-11-23" / "matcher_m3" / "data" / "opp_feat_m3_lr2.npz"}
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:5.0f}s] {s}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="*", default=[], help="來源:鍵，例如 m2:m2vs t1:v1；不給 = real")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(V13B / "val_dump.npz", allow_pickle=True)
    C, X, y, sizes, qid = d["C"], d["X"], d["y"], d["sizes"], d["qid"].astype(str)
    files, blocks_v = [], []
    for spec in args.feats:
        src, key = spec.split(":")
        of = np.load(SRC[src])
        files.append((src, key, of))
        vq = of["val_qid"].astype(str)
        assert len(set(vq)) == len(vq) and set(vq) == set(qid), f"{spec}：驗證題題號集合與 val_dump 不同"
        pos = {q: i for i, q in enumerate(vq)}
        blocks_v.append(of[f"val_{key}"][[pos[q] for q in qid]].astype(np.float64))
    if blocks_v:
        X = np.concatenate([X] + blocks_v, 1)
    log(f"驗證題 {len(y):,} 題，特徵 {X.shape[1]} 維（接 {args.feats or '無，real'}）")

    # quad_b：與 katago_stack.py fit 相同（全部題目標準化、l2 0.01）
    mu, sd = X.mean(0), X.std(0) + 1e-6
    th = fit_layer(C, (X - mu) / sd, y, "quad_b", 0.01)
    log(f"quad_b 擬合完成，溫度 t = {th[0]:.3f}")
    predict = fit_members(feats(C, X, sizes), y)
    log("LightGBM 3 種子與 MLP 5 種子擬合完成")

    for k in range(5):
        t = np.load(V13B / "test_dump" / f"test_probs_f{k}.npz", allow_pickle=True)
        qids = t["qids"].astype(str)
        Xt = t["X"]
        blocks_t = []
        for src, key, of in files:
            tpos = {q: i for i, q in enumerate(of["test_qid"].astype(str))}
            assert set(qids) == set(tpos), f"fold {k} 的測試題題號與 {src} 特徵檔不同"
            blocks_t.append(of[f"test_{key}"][[tpos[q] for q in qids]].astype(np.float64))
        if blocks_t:
            Xt = np.concatenate([Xt] + blocks_t, 1)
        Pq = softmax(layer_logits("quad_b", th, t["C"], (Xt - mu) / sd), axis=1)
        pg, pm = predict(feats(t["C"], Xt, t["sizes"]))
        P = geo([Pq, pg, pm])
        np.savez(out / f"probs_f{k}_blend.npz", qids=qids, probs=P, calibrated=True, katago=True)
        np.savez(out / f"probs_f{k}_quadb.npz", qids=qids, probs=Pq, calibrated=True, katago=True)
        log(f"fold {k}：{len(qids)} 題，混合與 quad_b 的決策不同 {int((decide_expected(Pq) != decide_expected(P)).sum())} 題")
    log(f"寫出 {out}")


if __name__ == "__main__":
    main()
