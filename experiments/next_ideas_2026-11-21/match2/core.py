# -*- coding: utf-8 -*-
"""match2 共用函式庫：輪廓庫（可扣除留出盤）、逐盤查詢對輪廓的相似度矩陣（cos / llr）。

評分公式與 opp_match/match_opp.py 相同（sqrt 計數 × IDF 的餘弦；多項式單純貝氏對數概似比，平滑 ALPHA），
差別：輪廓可以是「扣除留出盤」的 P'，IDF / 背景分布 / 輪廓統計都用 P' 重算，並排除 n'==0 的輪廓。
"""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD_DATA = PROJECT / "experiments" / "train_overlap_2026-11-17" / "data"
OPP_DATA = PROJECT / "experiments" / "next_ideas_2026-11-21" / "opp_match" / "data"
DATA = HERE / "data"
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
from scipy import sparse

ALL_FAMS = ["raw_own", "raw_seq", "can_own", "can_seq", "resp", "joseki", "place", "rawpos"]
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def rownorm(A):
    n = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    return sparse.csr_matrix(sparse.diags(1.0 / np.maximum(n, 1e-12)) @ A)


def cos_weight(X, idf):
    return rownorm(sparse.csr_matrix(X.sqrt().multiply(idf[None, :])))


def llr_weight(X, bg, alpha):
    W = X.copy()
    W.data = np.log1p(W.data / (alpha * bg[W.indices]))
    return W


class Lib:
    """輪廓庫。minus_holdout=True：輪廓扣除 hold.pkl 的全部留出盤（對照集用）；False：完整輪廓（實際套用用）。
    p_dir / g_dir：新增記號族的輪廓與留出盤矩陣所在資料夾（預設舊族從舊資料夾讀）。"""

    def __init__(self, fams=ALL_FAMS, minus_holdout=True, alpha=5.0, fam_dirs=None, alpha_f=None):
        self.fams = list(fams)
        self.alpha = alpha
        self.alpha_f = alpha_f or {}
        tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
        self.prof = tabs["prof"]
        self.pcol = self.prof.color.values
        npf = len(self.prof)
        hold = pd.read_pickle(DATA / "hold.pkl")
        self.H, ps = hold["H"], hold["ps"]
        if minus_holdout:
            self.n = ps.n.values.astype(np.float64)
            self.pstat = ps[["len_mean", "len_std", "last_own", "hd1"]].values
        else:
            self.n = self.prof.n.values.astype(np.float64)
            self.pstat = self.prof[["len_mean", "len_std", "last_own", "hd1"]].values
        self.rank = self.prof.rank_id.values.astype(int)
        self.valid = self.n >= 1
        self.cand = {c: np.flatnonzero((self.pcol == c) & self.valid) for c in (0, 1)}
        A_H = sparse.csr_matrix((np.ones(len(self.H)), (self.H.prow.values, np.arange(len(self.H)))), shape=(npf, len(self.H)))
        self.F = {}
        fam_dirs = fam_dirs or {}
        for f in self.fams:
            pd_, gd_ = fam_dirs.get(f, (OLD_DATA, DATA))
            P = sparse.load_npz(Path(pd_) / f"P_{f}.npz").tocsr().astype(np.float64)
            if minus_holdout:
                GH = sparse.load_npz(Path(gd_) / f"G_H_{f}.npz").tocsr().astype(np.float64)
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
            a = self.alpha_f.get(f, alpha)
            d = dict(P=P, idf=idf, bg=bg, n_p=n_p, V=V, alpha=a, L0=np.log(a / (n_p + a)))
            Pn = cos_weight(P, idf).astype(np.float32)
            W = llr_weight(P, bg, a).astype(np.float32)
            d["PnT"] = {c: sparse.csr_matrix(Pn[self.cand[c]].T) for c in (0, 1)}
            d["WT"] = {c: sparse.csr_matrix(W[self.cand[c]].T) for c in (0, 1)}
            self.F[f] = d
            del Pn, W
            log(f"輪廓庫 {f}：{V:,} 種記號")

    def sims(self, f, Q, n_q, c):
        """Q：查詢記號矩陣（nq × V，csr float32）；n_q：每查詢記號總數。回傳 (cos, llr) 兩個 (nq × 候選數) float32。"""
        d = self.F[f]
        Qn = cos_weight(Q.astype(np.float64), d["idf"]).astype(np.float32)
        cosm = (Qn @ d["PnT"][c]).toarray().astype(np.float32)
        L0 = d["L0"][self.cand[c]]
        llrm = (((Q @ d["WT"][c]).toarray() + n_q[:, None] * L0[None, :]) / np.maximum(n_q, 1)[:, None]).astype(np.float32)
        return cosm, llrm


def zrow(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)


def load_hold_queries(fams, split, g_dir=DATA):
    """留出盤查詢：回傳 (Hsub 表, {族: G (csr)}, {族: ntot})。split：1 評估、0 訓練。"""
    hold = pd.read_pickle(DATA / "hold.pkl")
    H = hold["H"]
    sel = np.flatnonzero(H.split.values == split)
    G, nt = {}, {}
    for f in fams:
        g = sparse.load_npz(Path(g_dir) / f"G_H_{f}.npz").tocsr() if (Path(g_dir) / f"G_H_{f}.npz").exists() else sparse.load_npz(DATA / f"G_H_{f}.npz").tocsr()
        G[f] = g[sel].astype(np.float32)
        nt[f] = np.asarray(G[f].sum(1)).ravel().astype(np.float32)
    return H.iloc[sel].reset_index(drop=True), G, nt


def true_rank_in(S, true_loc):
    """S：(nq × 候選) 分數；true_loc：每查詢真實輪廓在候選中的位置。回傳 1 起算名次。"""
    st = S[np.arange(len(S)), true_loc]
    return 1 + (S > st[:, None]).sum(1)
