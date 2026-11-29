# -*- coding: utf-8 -*-
"""T1 第五步：題目層「對手在庫」特徵（每題 11 維）。事先登記三種權重（不事後再挑）：
  v1 軟權重  w = c
  v2 門檻    w = c · 1[c >= 0.5]
  v3 銳化    w = c³
c = 逐盤信心 P(對手方第一名候選就是該對手 | A 世界特徵)，來自 analyze_opp2.py（只用「是不是本人」的標籤，不用等級；驗證題依折交叉擬合）。
每題特徵：10 維 = 各等級的加權直方圖 Σ_盤 w·1[第一名候選等級 = k] / 盤數；1 維 = 總信心 Σ_盤 w / 盤數。
輸出 data/opp_feat.npz：val_{v1,v2,v3}（10,000 × 11，列序 = 舊 tables.pkl 的驗證題序）、test_{v1,v2,v3}（800 × 11，列序 = tq）、
同時存 val 題號與測試題號。驗證題的候選已排除本題本人（match_opp.py）；沒有洩漏本題標籤：特徵只用其他玩家（庫內對手）的等級。
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
DATA = HERE / "data"
OLD_DATA = PROJECT / "experiments" / "train_overlap_2026-11-17" / "data"
TAG = os.environ.get("OPP_TAG", "")


def build(c, rtop, rows, nq, denom):
    out = {}
    for nm, w in (("v1", c), ("v2", c * (c >= 0.5)), ("v3", c ** 3)):
        F = np.zeros((nq, 11), np.float64)
        np.add.at(F, (rows, rtop), w)
        F[:, 10] = np.bincount(rows, weights=w, minlength=nq)
        out[nm] = (F / np.maximum(denom, 1)[:, None]).astype(np.float32)
    return out


def main():
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    prof, vq, tq = tabs["prof"], tabs["val"], tabs["test"]
    prank = prof.rank_id.values.astype(int)
    ms = pd.read_pickle(DATA / "meta_sets.pkl")
    cf = np.load(DATA / f"opp_conf{TAG}.npz")
    vo, to = np.load(DATA / f"match_VOPP{TAG}.npz"), np.load(DATA / f"match_TOPP{TAG}.npz")
    fv = build(cf["cV"], prank[vo["B_idx"][:, 0]], ms["vg_q"], len(vq), np.bincount(ms["vg_q"], minlength=len(vq)))
    ft = build(cf["cT"], prank[to["B_idx"][:, 0]], ms["qrow_t"], len(tq), np.bincount(ms["qrow_t"], minlength=len(tq)))
    np.savez(DATA / f"opp_feat{TAG}.npz", **{f"val_{k}": v for k, v in fv.items()}, **{f"test_{k}": v for k, v in ft.items()},
             val_qid=vq.question_id.values.astype(str), test_qid=tq.question_id.values.astype(str))
    for k in fv:
        print(k, "驗證題總信心平均", fv[k][:, 10].mean(), "測試題總信心平均", ft[k][:, 10].mean(), "非零題比例 驗證", (fv[k][:, 10] > 0).mean(), "測試", (ft[k][:, 10] > 0).mean())


if __name__ == "__main__":
    main()
