# -*- coding: utf-8 -*-
"""matcher_m3 共用函式庫（改自 match2\\core.py、m2.py，未修改原檔）。

差異：
  1. 留出盤改為「多組互不相交的分塊」：hold3.pkl 的 H3 表（blk = 0..NB-1 為訓練分塊，blk = 9 為評估留出盤 E），
     輪廓庫 Lib3(sub=[...]) 只扣除指定分塊，所以每個分塊的特徵由「不含它」的輪廓庫算出；實際套用（測試端與驗證題對手方）用完整輪廓庫 sub=[]。
  2. 第二階段候選數 K 由 100 改為 60，並在原 33 欄基本特徵 + 執色 1 欄之後附加 40 欄額外特徵（原始 cos / llr 絕對值、查詢記號數、家族票數與名次等）。
"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
NXT = PROJECT / "experiments" / "next_ideas_2026-11-21"
OLD_DATA = PROJECT / "experiments" / "train_overlap_2026-11-17" / "data"
OPP_DATA = NXT / "opp_match" / "data"
M2D = NXT / "match2" / "data"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402

WORK = DATA_ROOT / "m3_work"
WORK.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
from scipy import sparse

OLDF = ["raw_own", "raw_seq", "can_own", "can_seq", "resp", "joseki", "place", "rawpos"]
NEWF = ["own_long", "seq_long", "own_set", "corner"]
FAMS12 = OLDF + NEWF
K = 60
NB = 4
E_BLK = 9
T0 = time.time()
V2 = os.environ.get("M3_V2") == "1"   # 第二版額外特徵（Xe 66 欄）
PFX = "col2_" if V2 else "col_"


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def fam_dir(f):
    """(輪廓與詞彙所在資料夾)。"""
    return (M2D / "fam") if f in NEWF else OLD_DATA


def rownorm(A):
    n = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    return sparse.csr_matrix(sparse.diags(1.0 / np.maximum(n, 1e-12)) @ A)


def cos_weight(X, idf):
    return rownorm(sparse.csr_matrix(X.sqrt().multiply(idf[None, :])))


def llr_weight(X, bg, alpha):
    W = X.copy()
    W.data = np.log1p(W.data / (alpha * bg[W.indices]))
    return W


def load_hold3():
    return pd.read_pickle(WORK / "hold3.pkl")


class Lib3:
    """輪廓庫。sub：要從輪廓扣除的分塊代號清單（H3.blk 的值）；[] = 完整輪廓庫。"""

    def __init__(self, sub, fams=FAMS12, alpha=5.0):
        self.fams = list(fams)
        self.sub = list(sub)
        tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
        self.prof = tabs["prof"]
        self.pcol = self.prof.color.values
        npf = len(self.prof)
        hold = load_hold3()
        H = hold["H"]
        sel = np.flatnonzero(np.isin(H.blk.values, self.sub))
        self.sel = sel
        Hs = H.iloc[sel]
        prof = self.prof
        n0 = prof.n.values.astype(np.float64)
        cnt = np.bincount(Hs.prow.values, minlength=npf).astype(np.float64)
        # 輪廓統計：由完整輪廓的 (n, 平均, 標準差) 減去被扣除盤的和
        S0 = np.stack([n0 * prof.len_mean.values, n0 * (prof.len_std.values ** 2 + prof.len_mean.values ** 2),
                       n0 * prof.last_own.values, n0 * prof.hd1.values], 1)
        x = Hs.n_moves.values / 100.0
        gs = np.stack([x, x * x, Hs.last_own.values.astype(float), (Hs.hd.values == 1).astype(float)], 1)
        S1 = np.zeros_like(S0)
        for j in range(4):
            S1[:, j] = np.bincount(Hs.prow.values, weights=gs[:, j], minlength=npf)
        self.n = n0 - cnt
        nn = np.maximum(self.n, 1)[:, None]
        m = (S0 - S1) / nn
        self.pstat = np.stack([m[:, 0], np.sqrt(np.maximum(m[:, 1] - m[:, 0] ** 2, 0)), m[:, 2], m[:, 3]], 1)
        self.valid = self.n >= 1
        self.cand = {c: np.flatnonzero((self.pcol == c) & self.valid) for c in (0, 1)}
        A_H = sparse.csr_matrix((np.ones(len(Hs)), (Hs.prow.values, np.arange(len(Hs)))), shape=(npf, len(Hs)))
        self.F = {}
        for f in self.fams:
            P = sparse.load_npz(fam_dir(f) / f"P_{f}.npz").tocsr().astype(np.float64)
            if len(sel):
                GH = sparse.load_npz(WORK / f"G3_{f}.npz").tocsr()[sel].astype(np.float64)
                P = sparse.csr_matrix(P - A_H @ GH)
                P.data = np.maximum(P.data, 0)
                P.eliminate_zeros()
                del GH
            V = P.shape[1]
            vm = self.valid
            Pv = P[vm]
            df = np.asarray((Pv > 0).sum(0)).ravel()
            idf = np.log((vm.sum() + 1) / (df + 1)) + 1
            tot = np.asarray(Pv.sum(0)).ravel()
            bg = (tot + 1) / (tot.sum() + V)
            del Pv
            n_p = np.asarray(P.sum(1)).ravel()
            d = dict(P=None, idf=idf, bg=bg, n_p=n_p, V=V, alpha=alpha, L0=np.log(alpha / (n_p + alpha)))
            Pn = cos_weight(P, idf).astype(np.float32)
            W = llr_weight(P, bg, alpha).astype(np.float32)
            d["PnT"] = {c: sparse.csr_matrix(Pn[self.cand[c]].T) for c in (0, 1)}
            d["WT"] = {c: sparse.csr_matrix(W[self.cand[c]].T) for c in (0, 1)}
            self.F[f] = d
            del Pn, W, P
        log(f"輪廓庫完成（扣除分塊 {self.sub}，扣除 {len(sel):,} 盤；有效輪廓 {int(self.valid.sum())}）")

    def sims(self, f, Q, n_q, c):
        d = self.F[f]
        Qn = cos_weight(Q.astype(np.float64), d["idf"]).astype(np.float32)
        cosm = (Qn @ d["PnT"][c]).toarray().astype(np.float32)
        L0 = d["L0"][self.cand[c]]
        llrm = (((Q @ d["WT"][c]).toarray() + n_q[:, None] * L0[None, :]) / np.maximum(n_q, 1)[:, None]).astype(np.float32)
        return cosm, llrm


def zrow(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)


def stat_feats(lib, cand, qlen, qlast, qhd):
    ps = lib.pstat[cand]
    dl = (qlen[:, None] / 100.0 - ps[:, :, 0]) / (ps[:, :, 1] + 0.15)
    pl = ps[:, :, 2]
    ll = qlast[:, None] * np.log(pl + 0.05) + (1 - qlast[:, None]) * np.log(1 - pl + 0.05)
    ph = ps[:, :, 3]
    lh = qhd[:, None] * np.log(ph + 0.02) + (1 - qhd[:, None]) * np.log(1 - ph + 0.02)
    return np.stack([dl, ll, lh], 2).astype(np.float32)


def topk_features(lib, fams, G, nt, c, qs, w, qlen, qlast, qhd, excl=None, k=K, true_prow=None, worlds=("A",)):
    """第二階段特徵。回傳 {世界: dict(idx, Xb (基本 33 欄), Xe (額外 40 欄), S, y)}。
    Xb 與 match2 的 33 欄同義同序（K 不同）；Xe：raw cos×12（族序）、raw llr×12、S 在前 k 名內的 z、log1p 查詢記號數×12、
    家族票數（24 個原始分數中此候選為前 k 名第一的個數）、24 個原始分數名次的均值與最小值。"""
    cand = lib.cand[c]
    loc = np.full(len(lib.prof), -1)
    loc[cand] = np.arange(len(cand))
    nq = len(qs)
    rr = np.arange(nq)
    zs, raws = [], []
    for f in fams:
        cm, lm = lib.sims(f, G[f][qs], nt[f][qs], c)
        zs += [zrow(cm), zrow(lm)]
        raws += [cm, lm]
    logn = np.log(np.maximum(lib.n[cand], 1)).astype(np.float32)
    S = np.zeros((nq, len(cand)), np.float32)
    for wk, z in zip(w[:-1], zs):
        S += wk * z
    S += w[-1] * logn[None, :]
    t1 = sum(zs[:16])
    qtok = np.stack([np.log1p(nt[f][qs]) for f in fams], 1).astype(np.float32)  # (nq, 12)
    res = {}
    tl = ok_t = None
    if true_prow is not None:
        tl = loc[true_prow]
        ok_t = tl >= 0
    for world in worlds:
        out = {}
        if world == "A" and true_prow is not None:
            t_safe = np.where(ok_t, tl, 0)
            out["rank_full"] = np.where(ok_t, 1 + (S > S[rr, t_safe][:, None]).sum(1), -1)
            out["rank_t1"] = np.where(ok_t, 1 + (t1 > t1[rr, t_safe][:, None]).sum(1), -1)
        Sx = S.copy()
        if excl is not None:
            e = np.where(excl >= 0, loc[np.maximum(excl, 0)], -1)
            has = e >= 0
            Sx[rr[has], e[has]] = -np.inf
        if world == "B":
            Sx[rr[ok_t], tl[ok_t]] = -np.inf
        top = np.argpartition(-Sx, k, axis=1)[:, :k]
        ts = np.take_along_axis(Sx, top, 1)
        o = np.argsort(-ts, 1)
        top, ts = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
        gidx = cand[top]
        feats = [np.take_along_axis(z, top, 1) for z in zs]
        feats.append(np.take_along_axis(np.broadcast_to(logn[None, :], S.shape), top, 1))
        feats.append(ts)
        feats.append(ts - ts[:, :1])
        feats.append(np.broadcast_to(np.arange(k)[None, :], ts.shape).astype(np.float32))
        feats.append(ts - ts[:, 1:2])
        feats.append(np.take_along_axis(t1, top, 1))
        Xb = np.concatenate([np.stack(feats, 2), stat_feats(lib, gidx, qlen, qlast, qhd)], 2)
        # 額外特徵
        rawk = [np.take_along_axis(r, top, 1) for r in raws]  # 24 個 (nq, k)
        ex = list(rawk)
        ex.append((ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-6))
        for j in range(qtok.shape[1]):
            ex.append(np.broadcast_to(qtok[:, j:j + 1], ts.shape))
        R = np.stack(rawk, 2)  # (nq, k, 24)
        votes = (R == R.max(1, keepdims=True)).sum(2).astype(np.float32)
        rk = np.argsort(np.argsort(-R, axis=1), axis=1).astype(np.float32)  # 名次（0 起算）
        ex.append(votes)
        ex.append(rk.mean(2))
        ex.append(rk.min(2))
        if V2:
            # 前 k 名內的相對特徵：24 個原始分數的 z（k 名內）、S 的 softmax 熵、前 10 名內 S 的 z
            for r_ in rawk:
                ex.append((r_ - r_.mean(1, keepdims=True)) / (r_.std(1, keepdims=True) + 1e-6))
            Pk = logit_to_post(ts)
            ex.append(np.broadcast_to((-(Pk * np.log(Pk + 1e-12)).sum(1))[:, None], ts.shape))
            t10 = ts[:, :10]
            ex.append((ts - t10.mean(1, keepdims=True)) / (t10.std(1, keepdims=True) + 1e-6))
        Xe = np.stack(ex, 2)
        out.update(idx=gidx.astype(np.int32), Xb=Xb.astype(np.float32), Xe=Xe.astype(np.float32), S=ts)
        if true_prow is not None:
            out["y"] = (gidx == true_prow[:, None]).astype(np.float32)
        res[world] = out
    return res


def logit_to_post(L):
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)
