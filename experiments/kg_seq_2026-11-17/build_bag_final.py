# -*- coding: utf-8 -*-
"""v14：v13b 的各折混合機率與 bag 模型的各折測試機率取加權幾何平均，再 5 折平均、決策前軟化（combine_submissions.py）。

第 K 折的混合機率配第 K 折 bag 模型的測試輸出（和其他逐盤來源的配對方式一致）；題號用 question_id 對齊（bag 的測試檔是排序後的順序）。
bag 可以給多個資料夾（多個種子）：每折先把各種子的機率取算術平均，再當成一個 bag 輸出。

用法：python experiments/kg_seq_2026-11-17/build_bag_final.py --blend-dir <GO_DATA_ROOT>/runs/submit/20261117_v13b_序列模型混合 \
        --bag-dirs <GO_DATA_ROOT>/runs/kg_bag/d64_e8 [更多種子資料夾] --w 0.5 --out-dir <輸出資料夾>
輸出：probs_f{K}_bagblend.npz（格式同 probs_f{K}_kg.npz）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend-dir", required=True)
    ap.add_argument("--bag-dirs", nargs="+", required=True)
    ap.add_argument("--w", type=float, default=0.5, help="bag 的幾何權重")
    ap.add_argument("--bag-weights", nargs="+", type=float, default=None, help="各 bag 資料夾的算術平均權重（預設等權；不必先正規化）")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        b = np.load(Path(args.blend_dir) / f"probs_f{k}_blend.npz", allow_pickle=True)
        qids = b["qids"].astype(str)
        P = b["probs"].astype(np.float64)
        bag = None
        wts = args.bag_weights or [1.0] * len(args.bag_dirs)
        if len(wts) != len(args.bag_dirs):
            raise SystemExit("--bag-weights 的個數要和 --bag-dirs 相同")
        for d, wt in zip(args.bag_dirs, wts):
            z = np.load(Path(d) / f"test_fold{k}.npz")
            pos = {q: i for i, q in enumerate(z["question_id"].astype(str))}
            if set(pos) != set(qids):
                raise SystemExit(f"fold {k}：bag 的題號集合與混合機率不同")
            pk = np.exp(z["tgt"][[pos[q] for q in qids]].astype(np.float64))
            bag = wt * pk if bag is None else bag + wt * pk
        bag /= bag.sum(1, keepdims=True)
        Z = (1 - args.w) * np.log(np.clip(P, 1e-12, None)) + args.w * np.log(np.clip(bag, 1e-12, None))
        Z -= Z.max(1, keepdims=True)
        Q = np.exp(Z)
        Q /= Q.sum(1, keepdims=True)
        np.savez(out / f"probs_f{k}_bagblend.npz", qids=qids, probs=Q, calibrated=True, katago=True)
        print(f"fold {k}：{len(qids)} 題；混合與 bag 的決策不同 {int((P.argmax(1) != bag.argmax(1)).sum())} 題；"
              f"最終與混合的期望分數決策不同請看 combine 後的差異")
    print(f"寫出 {out}")


if __name__ == "__main__":
    main()
