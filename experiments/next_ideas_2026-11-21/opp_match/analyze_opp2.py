# -*- coding: utf-8 -*-
"""T1 第四步：對手在庫比例的第二種對照組，以及可用訊號量化（只用 CPU）。

A. 以「測試題本人方（TTGT，本人 98% 不在庫）」當不在庫的對照組（同一批測試盤、同一套記號），重估測試題對手方的 π；
   同時比較同一個輪廓執色池內，對手方與本人方的上尾比例。
B. 訊號量化（驗證題對手方逐盤）：依信心分組，看第一名候選等級與該題目標等級的關係。
   信心 c = P(第一名就是本人 | A 世界特徵)（在 CAL 的 A 池上訓練，標籤只有「是不是本人」，不使用等級；依題分 5 折交叉擬合）。
輸出 analyze_opp2.txt、data/opp_conf.npz（逐盤 c 與 log r，供特徵建構用）。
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
sys.path.insert(0, str(HERE))
from tools_no_throttle import no_throttle

no_throttle()

import lightgbm as lgb
import numpy as np
import pandas as pd

from analyze_opp import PARAMS, ROUNDS, desc, feats, mle, mle_fast, pseudo_mixture

DATA = HERE / "data"
TAG = os.environ.get("OPP_TAG", "")
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def main():
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    prof, vq, tq = tabs["prof"], tabs["val"], tabs["test"]
    ms = pd.read_pickle(DATA / "meta_sets.pkl")
    cal, vo, to, tt = (np.load(DATA / f"match_{n}{TAG}.npz") for n in ("CAL", "VOPP", "TOPP", "TTGT"))
    cal_qi, vg_q, qrow_t, tct = ms["cal_qi"], ms["vg_q"], ms["qrow_t"], ms["tct"]
    vcol, vfold = vq.color.values, vq.fold.values
    prank = prof.rank_id.values.astype(int)
    y_all = vq.rank_id.values.astype(int)
    rng = np.random.default_rng(1)

    # ---------- A ----------
    out("===== A. 以測試題本人方（不在庫對照組）重估測試題對手方的在庫比例 =====")
    XA = feats(cal["A_s"], cal["A_fam"], vcol[cal_qi])
    XBp = feats(tt["B_s"], tt["B_fam"], tct)
    XT = feats(to["B_s"], to["B_fam"], 1 - tct)
    fA = vfold[cal_qi]
    fT = qrow_t % 5
    lA, lBp, lT = np.zeros(len(XA)), np.zeros(len(XBp)), np.zeros(len(XT))
    for k in range(5):
        trA, trB = fA != k, fT != k
        mdl = lgb.train(PARAMS, lgb.Dataset(np.concatenate([XA[trA], XBp[trB]]), np.r_[np.ones(trA.sum()), np.zeros(trB.sum())]), num_boost_round=ROUNDS)
        off = np.log(trA.sum() / trB.sum())  # 類別不平衡的先驗位移（A 與對照組盤數不同），概似比要扣掉
        lA[~trA] = mdl.predict(XA[~trA], raw_score=True) - off
        lBp[~trB] = mdl.predict(XBp[~trB], raw_score=True) - off
        lT[~trB] = mdl.predict(XT[~trB], raw_score=True) - off
    out("log r：A（驗證本人方） " + desc(lA) + "；不在庫對照（測試題本人方） " + desc(lBp) + "；測試題對手方 " + desc(lT))
    for qn in (0.9, 0.99, 0.999):
        cut = np.quantile(lBp, qn)
        out(f"  超過對照組 {qn:.1%} 分位：A {np.mean(lA > cut):.4f}、對照 {np.mean(lBp > cut):.4f}、測試題對手方 {np.mean(lT > cut):.4f}")
    # 對照組與 A 的分類能力（純粹的「驗證 vs 測試」位移可能被當成在庫訊號，故用 A 對 B 的假混合驗證）
    out("假混合檢查（A = 驗證本人方，不在庫 = 測試題本人方，每次 1 萬盤）：" + pseudo_mixture(lA, lBp, 10000, rng))
    p, lo, hi = mle(lT)
    order = np.argsort(qrow_t, kind="stable")
    qs = qrow_t[order]
    st = np.r_[0, np.flatnonzero(qs[1:] != qs[:-1]) + 1, len(qs)]
    groups = [order[st[i]:st[i + 1]] for i in range(len(st) - 1)]
    bs = [mle_fast(lT[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]) for _ in range(100)]
    out(f"測試題對手方逐盤在庫比例 π（對照 = 測試題本人方）：MLE {p:.3f}（剖面概似 95% 區間 {lo:.3f} 到 {hi:.3f}；以題為單位 bootstrap 95% {np.quantile(bs, .025):.3f} 到 {np.quantile(bs, .975):.3f}）")
    pB = mle_fast(lBp)
    out(f"對照組自身 π {pB:.3f}（應接近 0；測試題本人約 2% 在庫）")
    for c in (0, 1):
        m_ = (1 - tct) == c
        mt_ = tct == c
        out(f"  輪廓執色池 {c}：測試題對手方 π {mle_fast(lT[m_]):.3f}（{int(m_.sum())} 盤）；對照組自身 π {mle_fast(lBp[mt_]):.3f}")
    for n in (5, 10, 15, 20):
        mm = tq.num_games.values[qrow_t] == n
        out(f"  測試 {n} 盤題：π {mle_fast(lT[mm]):.3f}")

    # ---------- B ----------
    out("\n===== B. 訊號量化（驗證題對手方逐盤） =====")
    # 信心 c：A 池第一名是不是本人
    tr_rows = vq.prow.values[cal_qi]
    hitA = (cal["A_idx"][:, 0] == tr_rows).astype(float)
    out(f"A 世界單盤第一名就是本人的比例 {hitA.mean():.3f}")
    # 對照組：B 池的第一名（B 世界沒有本人）
    cA = np.zeros(len(XA))
    XV = feats(vo["B_s"], vo["B_fam"], 1 - vcol[vg_q])
    cV = np.zeros(len(XV))
    XB = feats(cal["B_s"], cal["B_fam"], vcol[cal_qi])
    cB = np.zeros(len(XB))
    cpar = dict(PARAMS)
    for k in range(5):
        trm = fA != k
        mdl = lgb.train(cpar, lgb.Dataset(XA[trm], hitA[trm]), num_boost_round=ROUNDS)
        cA[~trm] = mdl.predict(XA[~trm])
        cB[~trm] = mdl.predict(XB[~trm])
        evq = vfold[vg_q] == k  # 驗證題對手方：用「不含該折題目」訓練的模型（折號沿用驗證折）
        # CAL 題只涵蓋部分驗證題；此處模型訓練折 ≠ k，套到折 k 的題目
        cV[evq] = mdl.predict(XV[evq])
    out(f"信心 c：A 世界平均 {cA.mean():.3f}（實際命中 {hitA.mean():.3f}）；B 世界平均 {cB.mean():.3f}；驗證題對手方平均 {cV.mean():.3f}")
    # 驗證題對手方第一名的等級 vs 該題目標等級
    ytop = y_all[vg_q]
    rtop = prank[vo["B_idx"][:, 0]]
    d = np.abs(rtop - ytop)
    # B 世界對照：本人方第一名（不含本人）的等級 vs 本人等級
    yB = y_all[cal_qi]
    rB = prank[cal["B_idx"][:, 0]]
    dB = np.abs(rB - yB)
    # 隨機基準：同執色池隨機一人
    base_eq = np.mean([(np.bincount(prank, minlength=10) / len(prank)) @ np.bincount(y_all, minlength=10) / len(y_all)])
    out(f"全部驗證題對手方第一名：等級完全相同 {np.mean(d == 0):.3f}、差一級以內 {np.mean(d <= 1):.3f}；相關 {np.corrcoef(rtop, ytop)[0, 1]:.3f}；"
        f"B 世界本人方第一名（不含本人）：相同 {np.mean(dB == 0):.3f}、差一級內 {np.mean(dB <= 1):.3f}、相關 {np.corrcoef(rB, yB)[0, 1]:.3f}；隨機同執色輪廓相同率約 {base_eq:.3f}")
    # A 世界：第一名是本人時等級必同；看 A 池第一名等級
    rA = prank[cal["A_idx"][:, 0]]
    dA = np.abs(rA - yB)
    out(f"A 世界單盤第一名等級：相同 {np.mean(dA == 0):.3f}、差一級內 {np.mean(dA <= 1):.3f}、相關 {np.corrcoef(rA, yB)[0, 1]:.3f}")
    out("依驗證題對手方信心 c 分組（c 越高越像「第一名就是該對手」）：")
    for q_lo, q_hi in ((0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.0001)):
        lo_, hi_ = np.quantile(cV, q_lo), np.quantile(cV, min(q_hi, 1.0))
        m_ = (cV >= lo_) & (cV <= hi_ if q_hi <= 1 else cV >= lo_)
        mB = (cB >= lo_) & (cB <= hi_ if q_hi <= 1 else cB >= lo_)
        mA = (cA >= lo_) & (cA <= hi_ if q_hi <= 1 else cA >= lo_)
        if m_.sum() < 5:
            continue
        out(f"  c 分位 [{q_lo:.3f}, {min(q_hi, 1):.3f}]（c {lo_:.3f} 到 {hi_:.3f}）：驗證題對手方 {int(m_.sum())} 盤 相同 {np.mean(d[m_] == 0):.3f}、差一級內 {np.mean(d[m_] <= 1):.3f}、相關 {np.corrcoef(rtop[m_], ytop[m_])[0, 1]:.3f}；"
            f"A 世界 {int(mA.sum())} 盤 本人命中 {hitA[mA].mean():.3f}、等級相同 {np.mean(dA[mA] == 0):.3f}、差一級內 {np.mean(dA[mA] <= 1):.3f}；"
            f"B 世界 {int(mB.sum())} 盤 相同 {np.mean(dB[mB] == 0):.3f}、差一級內 {np.mean(dB[mB] <= 1):.3f}")
    # 題目層：每題最高信心的那一盤
    qbest = pd.DataFrame({"q": vg_q, "c": cV, "r": rtop}).sort_values("c", ascending=False).drop_duplicates("q").set_index("q")
    qb = qbest.reindex(np.arange(len(vq)))
    ok = qb.c.notna().values
    dq = np.abs(qb.r.values[ok] - y_all[ok])
    out(f"每題最高信心那一盤（{int(ok.sum())} 題）：平均 c {qb.c[ok].mean():.3f}；等級相同 {np.mean(dq == 0):.3f}、差一級內 {np.mean(dq <= 1):.3f}")
    c_thr = np.quantile(qb.c[ok], 0.9)
    mm = qb.c.values[ok] >= c_thr
    out(f"  其中信心前 10% 的題（{int(mm.sum())} 題）：相同 {np.mean(dq[mm] == 0):.3f}、差一級內 {np.mean(dq[mm] <= 1):.3f}")

    # 測試題對手方信心：用 5 折平均
    XTo = feats(to["B_s"], to["B_fam"], 1 - tct)
    cT = np.zeros(len(XTo))
    for k in range(5):
        trm = fA != k
        mdl = lgb.train(cpar, lgb.Dataset(XA[trm], hitA[trm]), num_boost_round=ROUNDS)
        cT += mdl.predict(XTo) / 5
    out(f"測試題對手方信心 c 平均 {cT.mean():.3f}；c >= 驗證題對手方的 99 分位（{np.quantile(cV, .99):.3f}）的盤佔 {np.mean(cT >= np.quantile(cV, .99)):.4f}")
    np.savez(DATA / f"opp_conf{TAG}.npz", cV=cV, cT=cT, cA=cA, cB=cB, lT_null=lT)
    (HERE / f"analyze_opp2{TAG}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
