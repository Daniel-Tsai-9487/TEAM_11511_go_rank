# -*- coding: utf-8 -*-
"""v17 本地增益：玩家兩半交叉（5 次重複），多種子設定（成員與正式建置相同：quad_b、LightGBM 3 種子、MLP 5 種子），
對 v14b 組合（三成員混合 × bag 三種子，w 0.5、τ 0.5）加上對手在庫特徵。流程與 v16_build\\eval_v16_local.py --multiseed 相同（複本，不改原檔）。

變體（訓練與評估半邊都用驗證題原特徵）：
  real     不接新特徵（v14b）
  t1v1     v16：T1 的 11 維
  m2vs     match2 軟式 11 維（v17 主候選）
  t1m2     t1v1 + m2vs 同時（22 維）
測試分布位移的敏感性（同一組模型，只把「評估半邊」的新特徵換成依測試分布壓縮後的版本；訓練半邊維持原樣，等同於模型以驗證分布擬合、套用到測試分布）：
  shA  依盤數分層（N5/10/15/20）逐維分位數對映：驗證題第 j 維的分位數 → 同盤數測試題第 j 維的同分位數值
  shB  依盤數分層，只對映「總信心」（第 11 維）的分位數，等級直方圖 10 維等比例縮放（保留直方圖形狀）
輸出 eval_v17_local.txt、oof_v17.npz（各變體各版本各次重複的混合 × bag 之前的三成員混合機率，float32）。
用法：python -u eval_v17_local.py
"""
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
from tools_no_throttle import no_throttle

no_throttle()
sys.stdout.reconfigure(encoding="utf-8")
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from katago_stack import clustered_diff, fit_add, player_splits
from layer_blend import geo, mlp_fit_predict, soft
from src.metric import GAIN, decide_expected

BAG = (DATA_ROOT / "runs" / "kg_bag" / "d64_e8_ens3")
GBM = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8,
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


def shift_map(Fv, sv, Ft, st, mode):
    """把驗證題的 11 維新特徵依測試分布（依盤數分層）壓縮。mode A：逐維分位數對映；B：總信心分位數對映 + 直方圖等比例縮放。"""
    o = Fv.astype(np.float64).copy()
    for n in SIZES_LEVELS:
        iv, it = np.flatnonzero(sv == n), np.flatnonzero(st == n)
        if mode == "A":
            for j in range(Fv.shape[1]):
                u = (rankdata(Fv[iv, j]) - 0.5) / len(iv)
                o[iv, j] = np.quantile(Ft[it, j], u)
        else:
            s = Fv[iv, 10].astype(np.float64)
            u = (rankdata(s) - 0.5) / len(iv)
            s2 = np.quantile(Ft[it, 10], u)
            o[iv] = Fv[iv] * (s2 / np.maximum(s, 1e-9))[:, None]
    return o


def main():
    torch.set_num_threads(8)
    gs, ms = (0, 1, 2), (0, 1, 2, 3, 4)
    d = np.load(str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz"), allow_pickle=True)
    C, X, y, pid, sizes, fold = d["C"], d["X"], d["y"], d["pid"].astype(str), d["sizes"], d["fold"]
    qid = d["qid"].astype(str)
    bag_t = load_bag(qid, "tgt")
    tq = pd.read_pickle(PROJECT / "experiments" / "train_overlap_2026-11-17" / "data" / "tables.pkl")["test"]
    st = tq.num_games.values
    blocks = {}
    for nm, path, key in (("t1", NXT / "opp_match" / "data" / "opp_feat.npz", "v1"), ("m2", NXT / "match2" / "data" / "opp_feat_m2.npz", "m2vs")):
        of = np.load(path)
        assert (of["test_qid"].astype(str) == tq.question_id.astype(str).values).all()
        pos = {q: i for i, q in enumerate(of["val_qid"].astype(str))}
        Fv = of[f"val_{key}"][[pos[q] for q in qid]].astype(np.float64)
        Ft = of[f"test_{key}"].astype(np.float64)
        blocks[nm] = dict(orig=Fv, shA=shift_map(Fv, sizes, Ft, st, "A"), shB=shift_map(Fv, sizes, Ft, st, "B"))
        out(f"[{nm}] 驗證題總信心均值 {Fv[:, 10].mean():.4f}；測試題 {Ft[:, 10].mean():.4f}；對映後 shA {blocks[nm]['shA'][:, 10].mean():.4f}、shB {blocks[nm]['shB'][:, 10].mean():.4f}")
    spec = {"real": [], "t1v1": ["t1"], "m2vs": ["m2"], "t1m2": ["t1", "m2"]}
    Xv = {}  # (變體, 版本) → 完整矩陣
    for v, bl in spec.items():
        for ver in (("orig",) if not bl else ("orig", "shA", "shB")):
            Xv[(v, ver)] = np.concatenate([X] + [blocks[b][ver] for b in bl], 1)
    splits = player_splits(pid, 5)
    keys = list(Xv)
    Pb = {k: [] for k in keys}
    for r, halves in enumerate(splits):
        res = {k: np.zeros_like(C) for k in keys}  # 暫存各部分，下面用三成員
        parts = {k: [np.zeros_like(C), np.zeros_like(C), np.zeros_like(C)] for k in keys}
        for v, bl in spec.items():
            vers = [k for k in keys if k[0] == v]
            Xa = Xv[(v, "orig")]
            F_all = {k: np.concatenate([C, Xv[k], sizes[:, None]], 1) for k in vers}
            for tr, ev in halves:
                mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6
                fq = fit_add(C[tr], (Xa[tr] - mu) / sd, y[tr], "quad_b", 0.01)
                for k in vers:
                    parts[k][0][ev] = fq(C[ev], (Xv[k][ev] - mu) / sd)
                Ftr = F_all[(v, "orig")][tr]
                models = [lgb.train(dict(GBM, seed=s, bagging_seed=s, feature_fraction_seed=s), lgb.Dataset(Ftr, y[tr]), num_boost_round=150) for s in gs]
                Fev = np.concatenate([F_all[k][ev] for k in vers], 0)
                ne = F_all[vers[0]][ev].shape[0]
                pg = np.mean([m.predict(Fev) for m in models], 0)
                pm = np.mean([mlp_fit_predict(Ftr, y[tr], Fev, seed=s) for s in ms], 0)
                for i, k in enumerate(vers):
                    parts[k][1][ev] = pg[i * ne:(i + 1) * ne]
                    parts[k][2][ev] = pm[i * ne:(i + 1) * ne]
        for k in keys:
            Pb[k].append(geo(parts[k]))
        out(f"[{time.time() - T0:5.0f}s] 重複 {r + 1}/5 完成")
    np.savez_compressed(HERE / "oof_v17.npz", **{f"{k[0]}__{k[1]}": np.stack(Pb[k]).astype(np.float32) for k in keys}, y=y, pid=pid, fold=fold, sizes=sizes)

    def score(Pl, tau=0.5):
        return np.mean([GAIN[decide_expected(soft(P, tau)), y] for P in Pl], 0)

    def combo(P, w):
        return norm((1 - w) * lg(P) + w * lg(bag_t))

    out("設定：多種子（與正式建置相同：GBM 3、MLP 5）；玩家兩半交叉 5 次；τ 0.5；標準誤為玩家群集")
    ref_b = score(Pb[("real", "orig")])
    g_ref = {w: score([combo(P, w) for P in Pb[("real", "orig")]]) for w in (0.5, 0.4)}
    out(f"基準：三成員混合 real {ref_b.mean():.4f}；混合 × bag w 0.5 real {g_ref[0.5].mean():.4f}（v14b 記錄 0.7457）、w 0.4 {g_ref[0.4].mean():.4f}")
    G = {}
    for k in keys:
        for w in (0.5, 0.4):
            G[(k, w)] = score([combo(P, w) for P in Pb[k]])

    def line(name, g1, g0, w):
        dm, se = clustered_diff(g1 - g0, pid)
        fl = [(g1 - g0)[fold == f].mean() for f in range(5)]
        return (f"{name}（w {w}）：{g1.mean():.4f}，成對差 {dm:+.4f} ± {se:.4f}；各折 " + " ".join(f"{x:+.4f}" for x in fl)
                + f"（{sum(x > 0 for x in fl)}/5 折為正）；依盤數 " + " ".join(f"N{n} {(g1 - g0)[sizes == n].mean():+.4f}" for n in SIZES_LEVELS))

    out("\n===== 一、各變體對 v14b（real）的成對差（驗證題原分布）=====")
    for v in ("t1v1", "m2vs", "t1m2"):
        s1 = score(Pb[(v, "orig")])
        d1, se1 = clustered_diff(s1 - ref_b, pid)
        out(f"[{v}] 混合單獨 {s1.mean():.4f}（對基準 {d1:+.4f} ± {se1:.4f}）")
        for w in (0.5, 0.4):
            out("   " + line("× bag", G[((v, "orig"), w)], g_ref[w], w))
    out("\n===== 二、疊加與替換（以 w 0.5 為主）=====")
    for (a, b, nm) in (("m2vs", "t1v1", "m2vs 對 v16（t1v1）"), ("t1m2", "t1v1", "t1v1+m2vs 對 v16（t1v1）"), ("t1m2", "m2vs", "t1v1+m2vs 對 m2vs（v17 主候選）")):
        for w in (0.5, 0.4):
            out("   " + line(nm, G[((a, "orig"), w)], G[((b, "orig"), w)], w))
    out("\n===== 三、玩家為單位 bootstrap 與決策改變（m2vs 對 v14b，w 0.5）=====")
    dd = G[(("m2vs", "orig"), 0.5)] - g_ref[0.5]
    players = np.unique(pid)
    idx = {p: np.flatnonzero(pid == p) for p in players}
    rng = np.random.default_rng(0)
    bs = [dd[np.concatenate([idx[p] for p in rng.choice(players, len(players))])].mean() for _ in range(1000)]
    out(f"玩家為單位 bootstrap（1,000 次）95% 區間 {np.quantile(bs, .025):+.4f} 到 {np.quantile(bs, .975):+.4f}")
    for (a, b, nm) in (("m2vs", "real", "m2vs 對 v14b"), ("m2vs", "t1v1", "m2vs 對 v16"), ("t1m2", "m2vs", "t1v1+m2vs 對 m2vs")):
        ch = better = worse = 0
        for P0, P1 in zip(Pb[(b, "orig")], Pb[(a, "orig")]):
            da, db = decide_expected(soft(combo(P0, 0.5), 0.5)), decide_expected(soft(combo(P1, 0.5), 0.5))
            m = da != db
            ch += int(m.sum())
            better += int((GAIN[db, y] > GAIN[da, y])[m].sum())
            worse += int((GAIN[db, y] < GAIN[da, y])[m].sum())
        out(f"{nm}：決策改變（5 次重複平均每次）{ch / 5:.0f} / 10,000 題，其中分數變高 {better / 5:.0f}、變低 {worse / 5:.0f}")
    out("\n===== 四、測試分布位移敏感性（訓練用驗證題原特徵，評估半邊的新特徵依測試分布壓縮）=====")
    out("shA 逐維分位數對映（依盤數分層）；shB 總信心分位數對映 + 直方圖等比例縮放。增益欄 = 對 v14b 的成對差；縮水 = 1 - 對映後增益 / 原增益。")
    for v in ("t1v1", "m2vs", "t1m2"):
        for w in (0.5, 0.4):
            base = clustered_diff(G[((v, "orig"), w)] - g_ref[w], pid)[0]
            for ver in ("shA", "shB"):
                g1 = G[((v, ver), w)]
                dm, se = clustered_diff(g1 - g_ref[w], pid)
                fl = [(g1 - g_ref[w])[fold == f].mean() for f in range(5)]
                out(f"[{v} {ver}] w {w}：{g1.mean():.4f}，對 v14b {dm:+.4f} ± {se:.4f}（原分布 {base:+.4f}，縮水 {1 - dm / base:.1%}）；各折 "
                    + " ".join(f"{x:+.4f}" for x in fl) + f"（{sum(x > 0 for x in fl)}/5 折為正）")
    out("\n壓縮後相對 v16：")
    for ver in ("orig", "shA", "shB"):
        for w in (0.5, 0.4):
            a = G[(("m2vs", ver), w)] - G[(("t1v1", ver), w)]
            dm, se = clustered_diff(a, pid)
            out(f"   m2vs 對 t1v1（兩者都用 {ver} 評估）w {w}：{dm:+.4f} ± {se:.4f}；t1v1+m2vs 對 t1v1："
                + f"{clustered_diff(G[(('t1m2', ver), w)] - G[(('t1v1', ver), w)], pid)[0]:+.4f}")
    (HERE / "eval_v17_local.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
