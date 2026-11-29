# -*- coding: utf-8 -*-
"""match2 第七步：題目層「對手在庫」特徵（與 T1 的 v1 同為 11 維格式）。
  m2v1：硬式。每盤取兩階段第一名候選的等級，權重 = 校準信心 c；10 維等級加權直方圖 / 盤數 + 1 維 Σc / 盤數（同 T1 v1）。
  m2vs：軟式。每盤前 10 名候選各自的「是該對手的機率」q_j = P_j · c / P_1（P 為前 K 名 softmax，P_1 為第一名的 P；Σq 超過 1 時正規化），
        直方圖 = Σ_盤 Σ_j q_j · 1[等級_j = k] / 盤數，第 11 維 = Σ q / 盤數。
  m2v1t1：把 m2 的第一名換成「T1 與 m2 信心取大者」的混合（不用；保留 m2v1 與 m2vs 兩種，事先登記，不事後再挑）。
輸出 data/opp_feat_m2.npz：val_/test_ × {m2v1, m2vs}，與 val_qid、test_qid（列序同舊 tables.pkl）。"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *  # noqa


def build(c, rtop, rows, nq, denom):
    F = np.zeros((nq, 11), np.float64)
    np.add.at(F, (rows, rtop), c)
    F[:, 10] = np.bincount(rows, weights=c, minlength=nq)
    return (F / np.maximum(denom, 1)[:, None]).astype(np.float32)


def build_soft(m, rank, rows, nq, denom):
    P = m["P"].astype(np.float64)
    q = P * (m["c"][:, None] / np.maximum(P[:, :1], 1e-9))
    s = q.sum(1, keepdims=True)
    q = q / np.maximum(s, 1.0)
    F = np.zeros((nq, 11), np.float64)
    rk = rank[np.maximum(m["idx"], 0)]
    for j in range(q.shape[1]):
        np.add.at(F, (rows, rk[:, j]), q[:, j])
    F[:, 10] = np.bincount(rows, weights=q.sum(1), minlength=nq)
    return (F / np.maximum(denom, 1)[:, None]).astype(np.float32)


def main():
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    prof, vq, tq = tabs["prof"], tabs["val"], tabs["test"]
    prank = prof.rank_id.values.astype(int)
    ms = pd.read_pickle(OPP_DATA / "meta_sets.pkl")
    mv, mt = np.load(DATA / "m2_VOPP.npz"), np.load(DATA / "m2_TOPP.npz")
    dv = np.bincount(ms["vg_q"], minlength=len(vq))
    dt = np.bincount(ms["qrow_t"], minlength=len(tq))
    o = {}
    for nm, m, rows, nq, den in (("val", mv, ms["vg_q"], len(vq), dv), ("test", mt, ms["qrow_t"], len(tq), dt)):
        o[f"{nm}_m2v1"] = build(m["c"], prank[m["idx"][:, 0]], rows, nq, den)
        o[f"{nm}_m2vs"] = build_soft(m, prank, rows, nq, den)
    np.savez(DATA / "opp_feat_m2.npz", **o, val_qid=vq.question_id.values.astype(str), test_qid=tq.question_id.values.astype(str))
    for k in ("m2v1", "m2vs"):
        print(k, "驗證題總信心平均", o[f"val_{k}"][:, 10].mean(), "測試題", o[f"test_{k}"][:, 10].mean(),
              "非零題 驗證", (o[f"val_{k}"][:, 10] > 0).mean(), "測試", (o[f"test_{k}"][:, 10] > 0).mean())
    print("驗證題 c 平均", mv["c"].mean(), "測試題 c 平均", mt["c"].mean(), "c>=0.5 比率 驗證", np.mean(mv["c"] >= .5), "測試", np.mean(mt["c"] >= .5))
    for c in (0, 1):
        pass


if __name__ == "__main__":
    main()
