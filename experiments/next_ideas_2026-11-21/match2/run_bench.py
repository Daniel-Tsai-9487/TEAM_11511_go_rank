# -*- coding: utf-8 -*-
"""match2 第四步：在留出盤上訓練兩階段辨認器並與 T1 版比對辨認率（top-1 / 5 / 20）。

訓練只用訓練留出盤（split=0）：3,000 盤學第一階段線性權重（每執色一組）；另外 N_TR 盤產生第二階段（LightGBM）訓練資料。
評估用評估留出盤（split=1）的 N_EV 盤。所有輪廓都已扣除兩批留出盤，查詢的身分已知。
同時訓練信心校準器（A 世界：真實輪廓在庫；B 世界：真實輪廓被排除，標籤全為 0；兩者各占一半權重，等於假設對手在庫比例 0.5）。
輸出：bench.txt、data/models.pkl、data/bench_eval.npz。
"""
import argparse
import os
import pickle
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2 import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--ntr", type=int, default=12000)
ap.add_argument("--nev", type=int, default=15000)
ap.add_argument("--n1", type=int, default=3000)
ap.add_argument("--rounds", type=int, default=300)
args = ap.parse_args()
torch.set_num_threads(8)
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


lib = make_lib(True)
fams = FAMS12
Hall0, Gall0, nall0 = load_queries(fams, "H", 0)
Hall1, Gall1, nall1 = load_queries(fams, "H", 1)
sel1 = sample_sel(len(Hall0), args.n1, 1)
rest = np.setdiff1d(np.arange(len(Hall0)), sel1)
seltr = np.sort(np.random.default_rng(2).choice(rest, min(args.ntr, len(rest)), replace=False))
selev = sample_sel(len(Hall1), args.nev, 3)
out(f"第一階段 {len(sel1)} 盤；第二階段訓練 {len(seltr)} 盤；評估 {len(selev)} 盤")

# ---- 第一階段 ----
H1, G1, n1 = Hall0.iloc[sel1].reset_index(drop=True), {f: Gall0[f][sel1] for f in fams}, {f: nall0[f][sel1] for f in fams}
W = {}
for c in (0, 1):
    W[c], l = fit_stage1(lib, fams, G1, n1, H1, c)
    out(f"第一階段執色 {c}：loss {l:.4f}；權重 " + " ".join(f"{x:.2f}" for x in W[c]))
del G1, n1


def collect(Hs, Gs, ns, worlds):
    """回傳 {世界: dict(X, y, idx, color, qi, S, ...)}；qi 為 Hs 內列號。"""
    res = {w_: {k_: [] for k_ in ("X", "y", "idx", "color", "qi", "S")} for w_ in worlds}
    extra = {"rank_full": [], "rank_t1": [], "qi": []}
    t0 = time.time()
    for c in (0, 1):
        qi = np.flatnonzero(Hs.color.values == c)
        for s in range(0, len(qi), 500):
            q = qi[s:s + 500]
            r = topk_features(lib, fams, Gs, ns, c, q, W[c], Hs.n_moves.values[q].astype(np.float64), Hs.last_own.values[q].astype(np.float64),
                              (Hs.hd.values[q] == 1).astype(np.float64), true_prow=Hs.prow.values[q], worlds=worlds)
            for w_ in worlds:
                d = r[w_]
                X = np.concatenate([d["X"], np.full(d["X"].shape[:2] + (1,), c, np.float32)], 2)
                res[w_]["X"].append(X)
                res[w_]["y"].append(d["y"])
                res[w_]["idx"].append(d["idx"])
                res[w_]["S"].append(d["S"])
                res[w_]["color"].append(np.full(len(q), c))
                res[w_]["qi"].append(q)
            extra["rank_full"].append(r["A"]["rank_full"])
            extra["rank_t1"].append(r["A"]["rank_t1"])
            extra["qi"].append(q)
        out(f"  執色 {c} 完成（{time.time() - t0:.0f} 秒）")
    for w_ in worlds:
        res[w_] = {k_: np.concatenate(v) for k_, v in res[w_].items()}
    extra = {k_: np.concatenate(v) for k_, v in extra.items()}
    return res, extra


Htr, Gtr, ntr = Hall0.iloc[seltr].reset_index(drop=True), {f: Gall0[f][seltr] for f in fams}, {f: nall0[f][seltr] for f in fams}
Rtr, Etr = collect(Htr, Gtr, ntr, ("A", "B"))
out(f"訓練候選資料：A 世界真實輪廓在前 {K} 名 {Rtr['A']['y'].sum(1).mean():.3f}")
del Gtr, ntr
Hev, Gev, nev = Hall1.iloc[selev].reset_index(drop=True), {f: Gall1[f][selev] for f in fams}, {f: nall1[f][selev] for f in fams}
Rev, Eev = collect(Hev, Gev, nev, ("A", "B"))
del Gev, nev, Gall0, Gall1


def flat(d, rows=None):
    X, y = d["X"], d["y"]
    if rows is not None:
        X, y = X[rows], y[rows]
    return X.reshape(-1, X.shape[2]), y.reshape(-1)


# ---- 第二階段：2 折 OOF（供校準器）與全量模型 ----
rounds = args.rounds
fold = Rtr["A"]["qi"] % 2
oofL = {w_: np.zeros(Rtr[w_]["y"].shape, np.float32) for w_ in ("A", "B")}
for k in (0, 1):
    trn, tst = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    Xf, yf = flat(Rtr["A"], trn)
    mdl = lgb.train(GBM, lgb.Dataset(Xf, yf), num_boost_round=rounds)
    for w_ in ("A", "B"):
        X_, _ = flat(Rtr[w_], tst)
        oofL[w_][tst] = mdl.predict(X_, raw_score=True).reshape(len(tst), K)
    out(f"OOF 折 {k} 完成")
Xf, yf = flat(Rtr["A"])
final = lgb.train(GBM, lgb.Dataset(Xf, yf), num_boost_round=rounds)
imp = final.feature_importance("gain")
out("第二階段特徵重要度（gain 佔比，前 10）：" + "、".join(f"{i}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:10]))
LA = final.predict(Rev["A"]["X"].reshape(-1, Rev["A"]["X"].shape[2]), raw_score=True).reshape(-1, K)
LB = final.predict(Rev["B"]["X"].reshape(-1, Rev["B"]["X"].shape[2]), raw_score=True).reshape(-1, K)


def rank_of(L, y):
    o = np.argsort(-L, 1)
    ys = np.take_along_axis(y, o, 1)
    hit = ys.sum(1) > 0
    return np.where(hit, ys.argmax(1) + 1, 10 ** 6)


r_gb = rank_of(LA, Rev["A"]["y"])
# 評估對照：Eev 依 (執色, 批次) 順序拼接，Rev["A"]["qi"] 與之相同
r_full, r_t1 = Eev["rank_full"], Eev["rank_t1"]
ok = r_full > 0  # 真實輪廓不在候選池（n'==0）者排除
pcount = Hev.player_id.map(Hall1.groupby("player_id").size()).values
lib_games = pd.Series(lib.prof.n.values).groupby(lib.prof.player_id.values).sum()
wq = 1.0 / Hev.player_id.map(lib_games).values[Rev["A"]["qi"]].astype(float)


def rep(name, r, w=None):
    r = r[ok]
    s = f"{name:26s} " + " ".join(f"top{t} {np.mean(r <= t):.4f}" for t in (1, 5, 20, 100))
    if w is not None:
        ww = w[ok]
        s += "  | 玩家等權 " + " ".join(f"top{t} {np.sum(ww * (r <= t)) / ww.sum():.4f}" for t in (1, 5, 20))
    out(s + f"  n={ok.sum()}")


out("\n===== 留出盤辨認率（評估留出盤，已知身分）=====")
rep("T1 版（8 族 z 加總）", r_t1, wq)
rep("第一階段線性（12 族+先驗）", r_full, wq)
rep("兩階段（線性 + LightGBM）", r_gb, wq)
# 分群
colq = Rev["A"]["color"]
npr = lib.n[Hev.prow.values[Rev["A"]["qi"]]]
for lo, hi in ((1, 10), (10, 30), (30, 100), (100, 10 ** 6)):
    m = ok & (npr >= lo) & (npr < hi)
    out(f"  輪廓盤數 [{lo},{hi})：{m.sum()} 盤；T1 top1 {np.mean(r_t1[m] <= 1):.4f} → 兩階段 {np.mean(r_gb[m] <= 1):.4f}；top20 {np.mean(r_t1[m] <= 20):.4f} → {np.mean(r_gb[m] <= 20):.4f}")
for c in (0, 1):
    m = ok & (colq == c)
    out(f"  執色 {c}：T1 top1 {np.mean(r_t1[m] <= 1):.4f} → 兩階段 {np.mean(r_gb[m] <= 1):.4f}")

# ---- 信心校準器（OOF logit → 第一名是否正確）----
def cal_feats(L, S, X, idx, color):
    o = np.argsort(-L, 1)
    Ls = np.take_along_axis(L, o, 1)
    P = logit_to_post(Ls)
    Ss = np.take_along_axis(S, o, 1)
    t1 = o[:, 0]
    rr = np.arange(len(L))
    nfe = X.shape[2]
    ln_top = X[rr, t1, 2 * len(fams)]  # log n 欄
    return np.stack([Ls[:, 0], Ls[:, 0] - Ls[:, 1], P[:, 0], P[:, :5].sum(1), Ss[:, 0], Ss[:, 0] - Ss[:, 1], ln_top, color, Ls[:, 1], -(P * np.log(P + 1e-12)).sum(1)], 1), o


CAL_P = dict(objective="binary", learning_rate=0.05, num_leaves=8, min_data_in_leaf=50, verbose=-1, num_threads=8, feature_fraction=0.9)
fa, oa = cal_feats(oofL["A"], Rtr["A"]["S"], Rtr["A"]["X"], Rtr["A"]["idx"], Rtr["A"]["color"])
fb, ob = cal_feats(oofL["B"], Rtr["B"]["S"], Rtr["B"]["X"], Rtr["B"]["idx"], Rtr["B"]["color"])
ya = np.take_along_axis(Rtr["A"]["y"], oa[:, :1], 1).ravel()
Xc = np.concatenate([fa, fb])
yc = np.r_[ya, np.zeros(len(fb))]
wc = np.r_[np.full(len(fa), 0.5 / len(fa)), np.full(len(fb), 0.5 / len(fb))] * len(Xc)
cal = lgb.train(CAL_P, lgb.Dataset(Xc, yc, weight=wc), num_boost_round=150)
fa_e, oa_e = cal_feats(LA, Rev["A"]["S"], Rev["A"]["X"], Rev["A"]["idx"], Rev["A"]["color"])
fb_e, ob_e = cal_feats(LB, Rev["B"]["S"], Rev["B"]["X"], Rev["B"]["idx"], Rev["B"]["color"])
ca, cb = cal.predict(fa_e), cal.predict(fb_e)
ya_e = np.take_along_axis(Rev["A"]["y"], oa_e[:, :1], 1).ravel()
out(f"\n校準器（評估集）：A 世界第一名正確率 {ya_e.mean():.4f}，平均 c {ca.mean():.4f}；B 世界平均 c {cb.mean():.4f}")
for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    m = (ca >= lo) & (ca < hi)
    mb = (cb >= lo) & (cb < hi)
    out(f"  c ∈ [{lo:.1f},{hi:.1f})：A 世界 {m.sum()} 盤正確率 {ya_e[m].mean() if m.sum() else float('nan'):.3f}；B 世界 {mb.sum()} 盤")

pickle.dump(dict(W=W, final=final.model_to_string(), cal=cal.model_to_string(), fams=fams, K=K), open(DATA / "models.pkl", "wb"))
np.savez(DATA / "bench_eval.npz", r_t1=r_t1, r_full=r_full, r_gb=r_gb, ok=ok, ca=ca, cb=cb, ya=ya_e, qi=Rev["A"]["qi"], color=colq)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench.txt"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")
