# -*- coding: utf-8 -*-
"""把多個種子的 bag 輸出（kg_bag.py --out 的資料夾）取機率算術平均，寫成同格式的新資料夾。
用法：python experiments/kg_seq_2026-11-17/merge_bag_seeds.py --dirs d1 d2 d3 --out merged
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dirs", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for k in range(5):
    for kind in ("val", "test"):
        zs = [np.load(Path(d) / f"{kind}_fold{k}.npz") for d in args.dirs]
        q = zs[0]["question_id"]
        for z in zs[1:]:
            assert (z["question_id"] == q).all(), f"{kind} fold {k}：題號順序不同"
        res = {"question_id": q}
        for key in ("tgt", "opp"):
            p = np.mean([np.exp(z[key].astype(np.float64)) for z in zs], 0)
            p /= p.sum(1, keepdims=True)
            res[key] = np.log(np.clip(p, 1e-12, None)).astype(np.float32)
        np.savez(out / f"{kind}_fold{k}.npz", **res)
print(f"{len(args.dirs)} 個種子合併完成：{out}")
