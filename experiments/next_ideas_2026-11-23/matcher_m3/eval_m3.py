# -*- coding: utf-8 -*-
"""matcher_m3 題目層評估：把新辨認器的逐盤輸出（m3_<tag>_VOPP / TOPP）照 build_feat_m2.build_soft 做成 11 維 m3vs 特徵，
用與 v17_build\\eval_v17_local.py 完全相同的流程（玩家兩半交叉 5 次、GBM 3 種子、MLP 5 種子、quad_b、× bag 三種子、τ 0.5）算分，
對 v17 基準直接取成對差（基準 = v17_build\\oof_v17.npz 內 m2vs__orig 與 real__orig，同一流程所存）。
變體：m3（新特徵）、m3plc（安慰劑：對手方逐盤輸出在同執色池內打散，每次重複重新打散）。
另外報告：驗證 / 測試端特徵分布比（總信心均值、c >= 0.5 / 0.9 比率）。
用法：python -u eval_m3.py <tag> [--variants m3,m3plc] [--rerun_base] [--reps 5]
輸出 eval_m3_<tag>.txt、oof_m3_<tag>.npz
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
NXT = PROJECT / "experiments" / "next_ideas_2026-11-21"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(PROJECT / "experiments" / "kg_seq_2026-11-17"))
sys.path.insert(0, str(NXT / "match2"))
from tools_no_throttle import no_throttle

no_throttle()
sys.stdout.reconfigure(encoding="utf-8")
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from katago_stack import clustered_diff, fit_add, player_splits
from layer_blend import geo, mlp_fit_predict, soft
from src.metric import GAIN, decide_expected

BAG = (DATA_ROOT / "runs" / "kg_bag" / "d64_e8_ens3")
GBM = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=5,
           learning_rate=0.05, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5, lambda_l2=10.0)
T0 = time.time()
LINES = []
SIZES_LEVELS = (5, 10, 15, 20)


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def load_bag(qid, key):
    o = np.zeros((len(qid), 10))
    pos = {q: i for i, q in enumerate(qid)}
    for k in range(5):
        z = np.load(BAG / f"val_fold{k}.npz")
        for q, row in zip(z["question_id"].astype(str), z[key]):
            o[pos[q]] = np.exp(row)
    return o


def lg(P):
    return np.log(np.clip(P, 1e-12, None))


def norm(Z):
    Z = Z - Z.max(1, keepdims=True)
    e = np.exp(Z)
    return e / e.sum(1, keepdims=True)


def build_soft(idx, P, c, rank, rows, nq, denom):
    """與 match2\\build_feat_m2.build_soft 相同。"""
    P = P.astype(np.float64)
    q = P * (c.astype(np.float64)[:, None] / np.maximum(P[:, :1], 1e-9))
    s = q.sum(1, keepdims=True)
    q = q / np.maximum(s, 1.0)
    F = np.zeros((nq, 11), np.float64)
    rk = rank[np.maximum(idx, 0)]
    for j in range(q.shape[1]):
        np.add.at(F, (rows, rk[:, j]), q[:, j])
    F[:, 10] = np.bincount(rows, weights=q.sum(1), minlength=nq)
    return (F / np.maximum(denom, 1)[:, None]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--variants", default="m3")
    ap.add_argument("--rerun_base", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    GBM["num_threads"] = a.threads
    gs, ms_ = (0, 1, 2), (0, 1, 2, 3, 4)
    d = np.load(str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz"), allow_pickle=True)
    C, X, y, pid, sizes, fold = d["C"], d["X"], d["y"], d["pid"].astype(str), d["sizes"], d["fold"]
    qid = d["qid"].astype(str)
    bag_t = load_bag(qid, "tgt")
    tabs = pd.read_pickle(PROJECT / "experiments" / "train_overlap_2026-11-17" / "data" / "tables.pkl")
    vq, prof, tq = tabs["val"], tabs["prof"], tabs["test"]
    ms = pd.read_pickle(NXT / "opp_match" / "data" / "meta_sets.pkl")
    vg_q, qrow_t = ms["vg_q"], ms["qrow_t"]
    rank = prof.rank_id.values.astype(int)
    nq_v, nq_t = len(vq), len(tq)
    dv = np.bincount(vg_q, minlength=nq_v)
    dt = np.bincount(qrow_t, minlength=nq_t)
    mv = np.load(HERE / "data" / f"m3_{a.tag}_VOPP.npz")
    mt = np.load(HERE / "data" / f"m3_{a.tag}_TOPP.npz")
    m2v = np.load(NXT / "match2" / "data" / "m2_VOPP.npz")
    m2t = np.load(NXT / "match2" / "data" / "m2_TOPP.npz")
    F3v = build_soft(mv["idx"], mv["P"], mv["c"], rank, vg_q, nq_v, dv)
    F3t = build_soft(mt["idx"], mt["P"], mt["c"], rank, qrow_t, nq_t, dt)
    F2v = build_soft(m2v["idx"], m2v["P"], m2v["c"], rank, vg_q, nq_v, dv)
    F2t = build_soft(m2t["idx"], m2t["P"], m2t["c"], rank, qrow_t, nq_t, dt)
    np.savez(HERE / "data" / f"opp_feat_m3_{a.tag}.npz", val_m3vs=F3v, test_m3vs=F3t, val_qid=vq.question_id.values.astype(str), test_qid=tq.question_id.values.astype(str))
    out(f"[特徵] m3vs 總信心均值 驗證 {F3v[:, 10].mean():.4f} 測試 {F3t[:, 10].mean():.4f}（比 {F3t[:, 10].mean() / F3v[:, 10].mean():.3f}）；m2vs（v17）驗證 {F2v[:, 10].mean():.4f} 測試 {F2t[:, 10].mean():.4f}（比 {F2t[:, 10].mean() / F2v[:, 10].mean():.3f}）")
    for nm_, mm_v, mm_t in (("m3", mv, mt), ("m2", m2v, m2t)):
        cv, ct = mm_v["c"], mm_t["c"]
        out(f"[逐盤 c] {nm_}：均值 驗證 {cv.mean():.4f} 測試 {ct.mean():.4f}（{ct.mean() / cv.mean():.3f}）；" + "；".join(
            f"c>={th} 驗證 {np.mean(cv >= th):.4f} 測試 {np.mean(ct >= th):.4f}（{np.mean(ct >= th) / max(np.mean(cv >= th), 1e-9):.3f}）" for th in (0.5, 0.9, 0.99)))
    pos_vq = {q: i for i, q in enumerate(vq.question_id.astype(str).values)}
    ix = np.array([pos_vq[q] for q in qid])
    ocol = 1 - vq.color.values[vg_q]
    variants = a.variants.split(",")

    def placebo(rng):
        idx, P, c = mv["idx"].copy(), mv["P"].copy(), mv["c"].copy()
        for cc in (0, 1):
            g = np.flatnonzero(ocol == cc)
            pm = rng.permutation(g)
            idx[g], P[g], c[g] = mv["idx"][pm], mv["P"][pm], mv["c"][pm]
        return build_soft(idx, P, c, rank, vg_q, nq_v, dv)

    splits = player_splits(pid, 5)
    names = list(variants) + (["m2vs_rerun"] if a.rerun_base else [])
    Pb = {k: [] for k in names}
    for r, halves in enumerate(splits[:a.reps]):
        for k in names:
            if k == "m3":
                Fk = F3v
            elif k == "m3plc":
                Fk = placebo(np.random.default_rng(2000 + r))
            elif k == "m2vs_rerun":
                Fk = F2v
            else:
                raise ValueError(k)
            Xa = np.concatenate([X, Fk[ix].astype(np.float64)], 1)
            F_all = np.concatenate([C, Xa, sizes[:, None]], 1)
            parts = [np.zeros_like(C), np.zeros_like(C), np.zeros_like(C)]
            for tr, ev in halves:
                mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6
                parts[0][ev] = fit_add(C[tr], (Xa[tr] - mu) / sd, y[tr], "quad_b", 0.01)(C[ev], (Xa[ev] - mu) / sd)
                Ftr = F_all[tr]
                models = [lgb.train(dict(GBM, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(Ftr, y[tr]), num_boost_round=150) for s in gs]
                parts[1][ev] = np.mean([m.predict(F_all[ev]) for m in models], 0)
                parts[2][ev] = np.mean([mlp_fit_predict(Ftr, y[tr], F_all[ev], seed=s) for s in ms_], 0)
            Pb[k].append(geo(parts))
        out(f"[{time.time() - T0:5.0f}s] 重複 {r + 1}/{a.reps} 完成")
    np.savez_compressed(HERE / "data" / f"oof_m3_{a.tag}.npz", **{k: np.stack(v).astype(np.float32) for k, v in Pb.items()}, y=y, pid=pid, fold=fold, sizes=sizes)

    base = np.load(NXT / "v17_build" / "oof_v17.npz")
    P_real = list(base["real__orig"][:a.reps].astype(np.float64))
    P_v17 = list(base["m2vs__orig"][:a.reps].astype(np.float64))

    def score(Pl, tau=0.5):
        return np.mean([GAIN[decide_expected(soft(P, tau)), y] for P in Pl], 0)

    def combo(P, w):
        return norm((1 - w) * lg(P) + w * lg(bag_t))

    def G(Pl, w):
        return score([combo(P, w) for P in Pl])

    def line(name, g1, g0, w):
        dm, se = clustered_diff(g1 - g0, pid)
        fl = [(g1 - g0)[fold == f].mean() for f in range(5)]
        return (f"{name}（w {w}）：{g1.mean():.4f}，成對差 {dm:+.4f} ± {se:.4f}；各折 " + " ".join(f"{x:+.4f}" for x in fl)
                + f"（{sum(x > 0 for x in fl)}/5 折為正）；依盤數 " + " ".join(f"N{n} {(g1 - g0)[sizes == n].mean():+.4f}" for n in SIZES_LEVELS))

    out(f"\n===== 基準（oof_v17.npz，前 {a.reps} 次重複）=====")
    for w in (0.5, 0.4):
        out(f"real（v14b）w {w}：{G(P_real, w).mean():.4f}；v17（m2vs）w {w}：{G(P_v17, w).mean():.4f}")
    out("\n===== 各變體 =====")
    for k in names:
        for w in (0.5, 0.4):
            gk = G([p.astype(np.float64) for p in Pb[k]], w)
            out(line(f"{k} 對 v17", gk, G(P_v17, w), w))
            out(line(f"{k} 對 v14b", gk, G(P_real, w), w))
    (HERE / f"eval_m3_{a.tag}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
