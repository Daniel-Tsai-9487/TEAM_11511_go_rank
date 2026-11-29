# -*- coding: utf-8 -*-
"""T1 第三步：對手側在庫比例估計（只用 CPU、LightGBM 4 執行緒）。

兩個層級各做一次：
  逐盤：CAL（本人方逐盤，A = 本人在庫（扣掉該盤）、B = 本人不在庫）訓練「在庫 vs 不在庫」分類器（依題目分 5 折交叉擬合），
        對驗證題與測試題的對手方逐盤算概似比 r，最大概似估計對手在庫比例 π（以題為單位 bootstrap 區間）。
  整題：QCAL（10,000 驗證題本人方整題，與舊 analyze.py 同一做法）→ 驗證題與測試題的對手方整題加總。
先用校準集混合成假資料檢查估計量（真 π 0、0.05、0.1、0.3），也比較對手方分數分布與 B 世界分布的位移。
輸出 analyze_opp.txt 與 data/opp_scores.npz。
"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD_DATA = PROJECT / "experiments" / "train_overlap_2026-11-17" / "data"
sys.path.insert(0, str(PROJECT))
from tools_no_throttle import no_throttle

no_throttle()

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

DATA = HERE / "data"
T0 = time.time()
LINES = []
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=4, verbose=-1, seed=1)
ROUNDS = 200


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def feats(s, fam, color, extra=None):
    t1 = s[:, 0]
    cols = [t1, t1 - s[:, 1], t1 - s[:, 1:].mean(1), color.astype(np.float32)] + [fam[:, j] for j in range(fam.shape[1])]
    if extra is not None:
        cols.append(extra)
    return np.stack(cols, 1).astype(np.float32)


def mle(lr_):
    """max Σ log(π r + 1 − π)，π 在 [0, 1]；回傳 π 與剖面概似 95% 區間。"""
    r = np.exp(np.clip(lr_, -30, 30))
    f = lambda p: -np.log(p * r + 1 - p).sum()
    res = minimize_scalar(f, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-5))
    p0 = min(max(res.x, 0.0), 1.0)
    if f(0.0) <= f(p0) + 1e-9:
        p0 = 0.0
    grid = np.linspace(0, 1, 401)
    ll = np.array([-f(p) for p in grid])
    ci = grid[ll >= max(ll.max(), -f(p0)) - 1.92]
    return p0, ci.min(), ci.max()


def mle_fast(lr_):
    r = np.exp(np.clip(lr_, -30, 30))
    res = minimize_scalar(lambda p: -np.log(p * r + 1 - p).sum(), bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-5))
    return res.x if res.x > 1e-4 else 0.0


def cross_fit(XA, XB, grp_fold, X_apply):
    """XA、XB：A/B 池特徵；grp_fold：每列的折號；X_apply：要套用的各集合特徵（取 5 個折模型的平均）。"""
    n = len(XA)
    logr_A, logr_B = np.zeros(n), np.zeros(n)
    applied = [np.zeros(len(x)) for x in X_apply]
    for k in range(5):
        tr, ev = grp_fold != k, grp_fold == k
        Xtr = np.concatenate([XA[tr], XB[tr]])
        ytr = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
        mdl = lgb.train(PARAMS, lgb.Dataset(Xtr, ytr), num_boost_round=ROUNDS)
        logr_A[ev] = mdl.predict(XA[ev], raw_score=True)
        logr_B[ev] = mdl.predict(XB[ev], raw_score=True)
        for i, x in enumerate(X_apply):
            applied[i] += mdl.predict(x, raw_score=True) / 5
    return logr_A, logr_B, applied


def pseudo_mixture(logr_A, logr_B, n, rng, reps=30):
    res = []
    for pi_true in (0.0, 0.02, 0.05, 0.1, 0.3):
        est = []
        for _ in range(reps):
            ia = rng.integers(0, len(logr_A), n)
            ib = rng.integers(0, len(logr_B), n)
            fromA = rng.random(n) < pi_true
            est.append(mle_fast(np.where(fromA, logr_A[ia], logr_B[ib])))
        res.append(f"真 π {pi_true:.2f} → 估計平均 {np.mean(est):.3f}（標準差 {np.std(est):.3f}）")
    return "；".join(res)


def desc(v):
    return "中位數 %+.2f、90 分位 %+.2f、99 分位 %+.2f、99.9 分位 %+.2f" % tuple(np.quantile(v, [.5, .9, .99, .999]))


def main():
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    prof, vq, tq = tabs["prof"], tabs["val"], tabs["test"]
    ms = pd.read_pickle(DATA / "meta_sets.pkl")
    vfold = vq.fold.values
    vcol = vq.color.values
    rng = np.random.default_rng(0)
    out(f"重複盤檢查：訓練 100 萬盤前 80 手完全相同的重複 {ms['n_dup_tr']} 盤；測試盤與訓練盤前 80 手完全相同的 {ms['n_te_in_tr']} 盤")
    res_save = {}

    # ============ 逐盤 ============
    cal, vo, to = (np.load(DATA / f"match_{n}.npz") for n in ("CAL", "VOPP", "TOPP"))
    cal_qi = ms["cal_qi"]
    ccol = vcol[cal_qi]
    r = cal["rank_true"]
    out("===== 逐盤層級 =====")
    out(f"校準集：{len(cal_qi):,} 盤（2,000 個純驗證題）；A 世界單盤認人：本人排名 前 1 {np.mean(r <= 1):.3f}、前 5 {np.mean(r <= 5):.3f}、前 20 {np.mean(r <= 20):.3f}、前 100 {np.mean(r <= 100):.3f}（候選 約 7,900 個同執色輪廓）")
    XA = feats(cal["A_s"], cal["A_fam"], ccol)
    XB = feats(cal["B_s"], cal["B_fam"], ccol)
    vcolo = 1 - vcol[ms["vg_q"]]
    tcolo = 1 - ms["tct"]
    XV = feats(vo["B_s"], vo["B_fam"], vcolo)
    XT = feats(to["B_s"], to["B_fam"], tcolo)
    gfold = vfold[cal_qi]
    lA, lB, (lV, lT) = cross_fit(XA, XB, gfold, [XV, XT])
    auc = roc_auc_score(np.r_[np.ones(len(lA)), np.zeros(len(lB))], np.r_[lA, lB])
    out(f"逐盤 A 對 B 判別 AUC {auc:.3f}")
    out("第一名分數 t1：A 池 " + desc(cal["A_s"][:, 0]) + "；B 池 " + desc(cal["B_s"][:, 0]))
    out("                  驗證題對手方 " + desc(vo["B_s"][:, 0]) + "；測試題對手方 " + desc(to["B_s"][:, 0]))
    out("log r：A " + desc(lA) + "；B " + desc(lB))
    out("        驗證題對手方 " + desc(lV) + "；測試題對手方 " + desc(lT))
    for qn in (0.9, 0.99, 0.999):
        cut = np.quantile(lB, qn)
        out(f"  超過 B 的 {qn:.1%} 分位（log r > {cut:+.2f}）：A {np.mean(lA > cut):.4f}、B {np.mean(lB > cut):.4f}、驗證題對手方 {np.mean(lV > cut):.4f}、測試題對手方 {np.mean(lT > cut):.4f}")
    out("校準集假混合檢查（每次 1 萬盤）：" + pseudo_mixture(lA, lB, 10000, rng))
    for nm, lr_, qrow, nq in (("驗證題對手方", lV, ms["vg_q"], len(vq)), ("測試題對手方", lT, ms["qrow_t"], len(tq))):
        p, lo, hi = mle(lr_)
        # 以題為單位 bootstrap
        order = np.argsort(qrow, kind="stable")
        qs = qrow[order]
        starts = np.r_[0, np.flatnonzero(qs[1:] != qs[:-1]) + 1, len(qs)]
        groups = [order[starts[i]:starts[i + 1]] for i in range(len(starts) - 1)]
        bs = []
        for _ in range(100):
            pick = rng.integers(0, len(groups), len(groups))
            bs.append(mle_fast(lr_[np.concatenate([groups[i] for i in pick])]))
        out(f"逐盤在庫比例 π（{nm}，{len(lr_):,} 盤）：MLE {p:.3f}（剖面概似 95% 區間 {lo:.3f} 到 {hi:.3f}；以題為單位 bootstrap 95% {np.quantile(bs, .025):.3f} 到 {np.quantile(bs, .975):.3f}）")
    pA, pB_ = mle_fast(lA), mle_fast(lB)
    out(f"對照：校準集 A 自身 π {pA:.3f}、B 自身 π {pB_:.3f}")
    # 依對手執色與盤數分
    for c in (0, 1):
        m_ = vcolo == c
        m2 = tcolo == c
        out(f"  對手執色 {c}：驗證題 π {mle_fast(lV[m_]):.3f}、測試題 π {mle_fast(lT[m2]):.3f}")
    res_save.update(g_lA=lA, g_lB=lB, g_lV=lV, g_lT=lT)

    # ============ 整題加總 ============
    out("\n===== 整題加總層級（對手各盤記號加總成一個查詢） =====")
    qc, qv, qt = (np.load(DATA / f"match_{n}.npz") for n in ("QCAL", "QVOPP", "QTOPP"))
    pure = vq.pure.values
    used = np.log(np.maximum(vq.used.values, 1)).astype(np.float32)
    usedt = np.log(np.maximum(tq.used.values, 1)).astype(np.float32)
    r = qc["rank_true"]
    out(f"A 世界整題第一階段本人排名（純題）：前 1 {np.mean(r[pure] <= 1):.3f}、前 5 {np.mean(r[pure] <= 5):.3f}、前 20 {np.mean(r[pure] <= 20):.3f}、前 100 {np.mean(r[pure] <= 100):.3f}")
    XA = feats(qc["A_s"], qc["A_fam"], vcol, used)
    XB = feats(qc["B_s"], qc["B_fam"], vcol, used)
    XV = feats(qv["B_s"], qv["B_fam"], 1 - vcol, used)
    XT = feats(qt["B_s"], qt["B_fam"], 1 - tq.color.values, usedt)
    # 只用純題擬合；折號沿用驗證折；非純題的 A 世界不成立，不納入 A/B 評估
    pi_ = np.flatnonzero(pure)
    lA_p, lB_p, (lV_q, lT_q) = cross_fit(XA[pi_], XB[pi_], vfold[pi_], [XV, XT])
    auc = roc_auc_score(np.r_[np.ones(len(pi_)), np.zeros(len(pi_))], np.r_[lA_p, lB_p])
    out(f"整題 A 對 B 判別 AUC {auc:.3f}")
    out("第一名分數 t1：A 池 " + desc(qc["A_s"][pi_, 0]) + "；B 池 " + desc(qc["B_s"][pi_, 0]))
    out("                  驗證題對手方 " + desc(qv["B_s"][:, 0]) + "；測試題對手方 " + desc(qt["B_s"][:, 0]))
    out("log r：A " + desc(lA_p) + "；B " + desc(lB_p))
    out("        驗證題對手方（純題） " + desc(lV_q[pure]) + "；測試題對手方 " + desc(lT_q))
    out("假混合檢查（每次 800 題）：" + pseudo_mixture(lA_p, lB_p, 800, rng))
    pv, lo, hi = mle(lV_q[pure])
    out(f"整題在庫比例 π（驗證題對手方純題，{int(pure.sum())} 題）：MLE {pv:.3f}（剖面概似 95% 區間 {lo:.3f} 到 {hi:.3f}）")
    pt, lo, hi = mle(lT_q)
    bs = [mle_fast(lT_q[rng.integers(0, len(lT_q), len(lT_q))]) for _ in range(200)]
    out(f"整題在庫比例 π（測試題對手方，800 題）：MLE {pt:.3f}（剖面概似 95% 區間 {lo:.3f} 到 {hi:.3f}；bootstrap 95% {np.quantile(bs, .025):.3f} 到 {np.quantile(bs, .975):.3f}）")
    for n in (5, 10, 15, 20):
        mm = tq.num_games.values == n
        p_, l_, h_ = mle(lT_q[mm])
        out(f"  測試 {n} 盤：π {p_:.3f}（{l_:.3f} 到 {h_:.3f}）")
    res_save.update(q_lA=lA_p, q_lB=lB_p, q_lV=lV_q, q_lT=lT_q)
    np.savez(DATA / "opp_scores.npz", **res_save)
    out(f"\n共 {time.time() - T0:.0f} 秒")
    (HERE / "analyze_opp.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
