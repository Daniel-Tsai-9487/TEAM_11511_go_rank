# -*- coding: utf-8 -*-
"""T1 第二步：逐盤（與整題加總）的庫內比對（只用 CPU、單一行程）。

評分沿用 experiments/train_overlap_2026-11-17/match.py 的第一階段：8 個記號族，每族兩種相似度
（cos：sqrt 計數 × IDF 的餘弦；llr：多項式單純貝氏對數概似比），每個查詢在同執色全部輪廓上各自標準化成 z，
s1 = Σ 族 (z_cos + z_llr)。差別：
  1. 查詢可以是單盤（逐盤記號矩陣），也可以是整題加總；
  2. 對手方查詢比對「對手執色」的輪廓（候選輪廓執色 = 對手執色）；
  3. 本人方校準查詢：A 世界 = 本人輪廓扣掉該查詢用掉的盤（與 match.py 相同），B 世界 = 本人輪廓整個排除；
  4. 驗證題的對手方查詢要排除該題本人（本人那一欄，遮掉，以免本人其他執色輪廓或風格相似造成人為命中；測試題 98% 的本人不在庫）。
每個查詢輸出池內前 10 名候選（全域輪廓列號）與 s1、第一名的 8 族分項 z 和。

用法：python -u match_opp.py [集合名 ...]（預設全部：CAL VOPP TOPP QCAL QVOPP QTOPP）
  CAL   本人方逐盤校準（2,000 個純驗證題）  VOPP 全部驗證題的對手方逐盤  TOPP 測試題對手方逐盤
  QCAL  本人方整題（10,000 驗證題，與舊 QV 相同）  QVOPP 驗證題對手方整題加總  QTOPP 測試題對手方整題加總
"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD_DATA = PROJECT / "experiments" / "train_overlap_2026-11-17" / "data"
sys.path.insert(0, str(PROJECT))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import pandas as pd
from scipy import sparse

DATA = HERE / "data"
ALL_FAMS = ["raw_own", "raw_seq", "can_own", "can_seq", "resp", "joseki", "place", "rawpos"]
FAMS = os.environ.get("OPP_FAMS", ",".join(ALL_FAMS)).split(",")  # 子集（例如只用本人方記號）
TAG = os.environ.get("OPP_TAG", "")
ALPHA = 5.0
K = 10
CHUNK = 500
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def rownorm(A):
    n = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    return sparse.csr_matrix(sparse.diags(1.0 / np.maximum(n, 1e-12)) @ A)


def rowdot(A, B):
    return np.asarray(A.multiply(B).sum(1)).ravel()


class Lib:
    """輪廓庫：每族的 IDF、背景分布、各執色的轉置權重矩陣。"""

    def __init__(self):
        tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
        self.prof, self.vq, self.tq = tabs["prof"], tabs["val"], tabs["test"]
        self.pcol = self.prof.color.values
        npf = len(self.prof)
        self.F = {}
        for f in FAMS:
            P = sparse.load_npz(OLD_DATA / f"P_{f}.npz").tocsr().astype(np.float64)
            V = P.shape[1]
            df = np.asarray((P > 0).sum(0)).ravel()
            idf = np.log((npf + 1) / (df + 1)) + 1
            tot = np.asarray(P.sum(0)).ravel()
            bg = (tot + 1) / (tot.sum() + V)
            n_p = np.asarray(P.sum(1)).ravel()
            d = dict(P=P, idf=idf, bg=bg)
            d["cosw"] = lambda X, idf=idf: rownorm(sparse.csr_matrix(X.sqrt().multiply(idf[None, :])))

            def llrw(X, bg=bg):
                W = X.copy()
                W.data = np.log1p(W.data / (ALPHA * bg[W.indices]))
                return W
            d["llrw"] = llrw
            Pn, W = d["cosw"](P).astype(np.float32), llrw(P).astype(np.float32)
            d["PnT_c"] = [sparse.csr_matrix(Pn[self.pcol == c].T) for c in (0, 1)]
            d["WT_c"] = [sparse.csr_matrix(W[self.pcol == c].T) for c in (0, 1)]
            d["L0"] = np.log(ALPHA / (n_p + ALPHA))
            self.F[f] = d
            del Pn, W
            log(f"輪廓庫 {f}：{V:,} 種記號")


def run_set(lib, name, G, ntot, cand_color, mod_row=None, excl_row=None):
    """G：族 → (n × V) 查詢記號矩陣；ntot：族 → 每查詢記號總數；cand_color：每查詢要比對的輪廓執色。
    mod_row：A 世界的本人輪廓列號（扣掉查詢）；excl_row：B 池要排除的輪廓列號。"""
    n = len(cand_color)
    out = dict(B_idx=np.full((n, K), -1, np.int32), B_s=np.full((n, K), -np.inf, np.float32), B_fam=np.zeros((n, len(FAMS)), np.float32))
    if mod_row is not None:
        out.update(A_idx=np.full((n, K), -1, np.int32), A_s=np.full((n, K), -np.inf, np.float32), A_fam=np.zeros((n, len(FAMS)), np.float32),
                   s_true=np.zeros(n, np.float32), fam_true=np.zeros((n, len(FAMS)), np.float32), rank_true=np.zeros(n, np.int32))
    Gn = {f: G[f].tocsr().astype(np.float32) for f in FAMS}
    for c in (0, 1):
        pidx = np.flatnonzero(lib.pcol == c)
        loc = np.full(len(lib.prof), -1)
        loc[pidx] = np.arange(len(pidx))
        qall = np.flatnonzero(cand_color == c)
        for s0 in range(0, len(qall), CHUNK):
            qi = qall[s0:s0 + CHUNK]
            nq = len(qi)
            rr = np.arange(nq)
            tl = loc[mod_row[qi]] if mod_row is not None else None
            ex = loc[excl_row[qi]] if excl_row is not None else np.full(nq, -1)
            zs = {}
            s1 = np.zeros((nq, len(pidx)), np.float32)
            for j, f in enumerate(FAMS):
                d = lib.F[f]
                Q = Gn[f][qi]
                n_q = ntot[f][qi].astype(np.float64)
                Qn = d["cosw"](Q.astype(np.float64)).astype(np.float32)
                cosm = (Qn @ d["PnT_c"][c]).toarray().astype(np.float32)
                llrm = (((Q @ d["WT_c"][c]).toarray() + n_q[:, None] * d["L0"][pidx][None, :]) / np.maximum(n_q, 1)[:, None]).astype(np.float32)
                if mod_row is not None:
                    Pm = d["P"][mod_row[qi]] - Q.astype(np.float64)
                    Pm.data = np.maximum(Pm.data, 0)
                    Pm.eliminate_zeros()
                    n_pm = np.asarray(Pm.sum(1)).ravel()
                    cosm[rr, tl] = rowdot(Qn.astype(np.float64), d["cosw"](Pm))
                    llrm[rr, tl] = (rowdot(Q.astype(np.float64), d["llrw"](Pm)) + n_q * np.log(ALPHA / (n_pm + ALPHA))) / np.maximum(n_q, 1)
                mc, sc = cosm.mean(1, keepdims=True), cosm.std(1, keepdims=True) + 1e-6
                ml, sl = llrm.mean(1, keepdims=True), llrm.std(1, keepdims=True) + 1e-6
                zs[f] = ((cosm - mc) / sc + (llrm - ml) / sl).astype(np.float32)
                s1 += zs[f]
            sB = s1.copy()
            has_ex = ex >= 0
            sB[rr[has_ex], ex[has_ex]] = -np.inf
            pools = [("B", sB)]
            if mod_row is not None:
                pools.append(("A", s1))
            for nm, S in pools:
                top = np.argpartition(-S, K, axis=1)[:, :K]
                ts = np.take_along_axis(S, top, 1)
                o = np.argsort(-ts, 1)
                top, ts = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
                out[f"{nm}_idx"][qi] = pidx[top]
                out[f"{nm}_s"][qi] = ts
                out[f"{nm}_fam"][qi] = np.stack([zs[f][rr, top[:, 0]] for f in FAMS], 1)
            if mod_row is not None:
                st = s1[rr, tl]
                out["s_true"][qi] = st
                out["fam_true"][qi] = np.stack([zs[f][rr, tl] for f in FAMS], 1)
                out["rank_true"][qi] = 1 + (sB > st[:, None]).sum(1)
            if (s0 // CHUNK) % 20 == 0:
                log(f"{name} 執色 {c}：{s0 + nq}/{len(qall)}")
    return out


def load_G(nm):
    G = {f: sparse.load_npz(DATA / f"G_{nm}_{f}.npz").tocsr() for f in FAMS}
    nt = np.load(DATA / f"ntot_{nm}.npz")
    return G, {f: nt[f] for f in FAMS}


def main():
    names = sys.argv[1:] or ["CAL", "VOPP", "TOPP", "QCAL", "QVOPP", "QTOPP"]
    lib = Lib()
    ms = pd.read_pickle(DATA / "meta_sets.pkl")
    vq, tq, prof = lib.vq, lib.tq, lib.prof
    key_of = {(p, c): i for i, (p, c) in enumerate(zip(prof.player_id.values, lib.pcol))}
    vcol = vq.color.values
    for nm in names:
        if nm == "CAL":
            G, nt = load_G("CAL")
            qi = ms["cal_qi"]
            res = run_set(lib, nm, G, nt, vcol[qi], mod_row=vq.prow.values[qi], excl_row=vq.prow.values[qi])
        elif nm == "VOPP":
            G, nt = load_G("VOPP")
            qi = ms["vg_q"]
            x_row = np.array([key_of.get((p, 1 - c), -1) for p, c in zip(vq.player_id.values, vcol)])
            res = run_set(lib, nm, G, nt, 1 - vcol[qi], excl_row=x_row[qi])
        elif nm == "TOPP":
            G, nt = load_G("TOPP")
            res = run_set(lib, nm, G, nt, 1 - ms["tct"])
        elif nm == "TTGT":
            G, nt = load_G("TTGT")
            res = run_set(lib, nm, G, nt, ms["tct"])
        elif nm in ("QCAL", "QVOPP", "QTOPP"):
            if nm == "QCAL":
                G = {f: sparse.load_npz(OLD_DATA / f"QV_{f}.npz").tocsr() for f in FAMS}
                nt = {f: np.asarray(G[f].sum(1)).ravel() for f in FAMS}
                res = run_set(lib, nm, G, nt, vcol, mod_row=vq.prow.values, excl_row=vq.prow.values)
            else:
                src = "VOPP" if nm == "QVOPP" else "TOPP"
                Gg, ntg = load_G(src)
                if nm == "QVOPP":
                    rows, nq_ = ms["vg_q"], len(vq)
                    qcol = 1 - vcol
                else:
                    rows, nq_ = ms["qrow_t"], len(tq)
                    qcol = 1 - tq.color.values
                A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, np.arange(len(rows)))), shape=(nq_, len(rows)))
                G = {f: sparse.csr_matrix(A @ Gg[f]) for f in FAMS}
                nt = {f: A @ ntg[f] for f in FAMS}
                x_row = None
                if nm == "QVOPP":
                    x_row = np.array([key_of.get((p, 1 - c), -1) for p, c in zip(vq.player_id.values, vcol)])
                res = run_set(lib, nm, G, nt, qcol, excl_row=x_row)
        np.savez(DATA / f"match_{nm}{TAG}.npz", **res)
        log(f"{nm} 完成")


if __name__ == "__main__":
    main()
