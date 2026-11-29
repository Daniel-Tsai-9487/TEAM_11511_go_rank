# -*- coding: utf-8 -*-
"""match2 兩階段單盤辨認器。

第一階段（全池、線性）：每個（查詢，候選輪廓）有 12 族 × (cos, llr) 的查詢內 z 分數與 log 盤數先驗，
  以 softmax 交叉熵學一組線性權重（每執色一組），得到全池分數 S，取前 K 名。
第二階段（前 K 名重排）：LightGBM 二元分類，特徵 = 25 個 z 特徵、S、S 的名次與離第一名的差距、log 盤數、
  查詢與輪廓的手數／最後一手／讓子統計差；輸出 logit。
後驗：前 K 名 logit 做 softmax，再以「第一名是否正確」的校準器得到信心 c（見 calib）。
"""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import *  # noqa

import lightgbm as lgb
import torch

OLDF = list(ALL_FAMS)
NEWF = ["own_long", "seq_long", "own_set", "corner"]
FAMS12 = OLDF + NEWF
FD = {f: (DATA / "fam", DATA / "fam") for f in NEWF}
K = 100


def make_lib(minus_holdout=True, fams=FAMS12):
    return Lib(fams=fams, minus_holdout=minus_holdout, fam_dirs=FD)


def load_queries(fams, which, split=None, sel=None):
    """which = 'H'（留出盤，split 指定）。回傳 (表, G, nt)。"""
    H, G, nt = load_hold_queries(fams, split, g_dir=DATA / "fam")
    if sel is not None:
        H = H.iloc[sel].reset_index(drop=True)
        G = {f: G[f][sel] for f in fams}
        nt = {f: nt[f][sel] for f in fams}
    return H, G, nt


def sample_sel(n_total, n, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, min(n, n_total), replace=False))


def zlist(lib, fams, G, nt, c, qs):
    """查詢 qs（對 G 的列號）對執色 c 候選的 z 特徵清單 [cos_f1, llr_f1, cos_f2, ...]，各 (nq, ncand) float32。"""
    out = []
    for f in fams:
        cm, lm = lib.sims(f, G[f][qs], nt[f][qs], c)
        out += [zrow(cm), zrow(lm)]
    return out


def stat_feats(lib, c, cand, qlen, qlast, qhd):
    """查詢（手數 qlen、本人最後一手 qlast、讓子 qhd，皆 (nq,)）對候選輪廓的統計差（nq, kc, 3）。cand：(nq, kc) 全域輪廓列號。"""
    ps = lib.pstat[cand]  # (nq, kc, 4)
    dl = (qlen[:, None] / 100.0 - ps[:, :, 0]) / (ps[:, :, 1] + 0.15)
    pl = ps[:, :, 2]
    ll = qlast[:, None] * np.log(pl + 0.05) + (1 - qlast[:, None]) * np.log(1 - pl + 0.05)
    ph = ps[:, :, 3]
    lh = qhd[:, None] * np.log(ph + 0.02) + (1 - qhd[:, None]) * np.log(1 - ph + 0.02)
    return np.stack([dl, ll, lh], 2).astype(np.float32)


def fit_stage1(lib, fams, G, nt, Hq, c, chunk=500, iters=4):
    """用查詢集 (Hq, G, nt)（其真實輪廓在 Hq.prow）學執色 c 的線性權重。回傳 w（長度 2*len(fams)+1）。"""
    qi = np.flatnonzero(Hq.color.values == c)
    cand = lib.cand[c]
    loc = {p: i for i, p in enumerate(cand)}
    logn = np.log(np.maximum(lib.n[cand], 1)).astype(np.float32)
    Zs, tls = [], []
    for s in range(0, len(qi), chunk):
        q = qi[s:s + chunk]
        tl = np.array([loc.get(p, -1) for p in Hq.prow.values[q]])
        zs = zlist(lib, fams, G, nt, c, q)
        zs.append(np.broadcast_to(logn[None, :], zs[0].shape))
        Zs.append(np.stack(zs, 2)[tl >= 0])
        tls.append(tl[tl >= 0])
    Z = torch.from_numpy(np.concatenate(Zs))
    y = torch.from_numpy(np.concatenate(tls))
    w = torch.zeros(Z.shape[2], requires_grad=True)
    with torch.no_grad():
        w[:-1] = 1.0
    opt = torch.optim.LBFGS([w], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(Z @ w, y)
        l.backward()
        return l
    for _ in range(iters):
        opt.step(closure)
    return w.detach().numpy().astype(np.float32), float(closure().item())


def topk_features(lib, fams, G, nt, c, qs, w, qlen, qlast, qhd, excl=None, k=K, true_prow=None, worlds=("A",)):
    """第二階段特徵。回傳 {世界: dict}；世界 "A"：照常；"B"：把真實輪廓從候選排除（要給 true_prow）。
    dict：idx（全域輪廓列號, nq×k）、X（nq×k×nf）、S（nq×k）、y（候選是否為真實輪廓）；A 世界另有 rank_full（真實輪廓在全池線性分數名次）、rank_t1（T1 版 8 族名次）。
    excl：(nq,) 要從候選排除的輪廓列號（驗證題的本人，-1 表示無）。"""
    cand = lib.cand[c]
    loc = np.full(len(lib.prof), -1)
    loc[cand] = np.arange(len(cand))
    nq = len(qs)
    rr = np.arange(nq)
    zs = zlist(lib, fams, G, nt, c, qs)
    logn = np.log(np.maximum(lib.n[cand], 1)).astype(np.float32)
    S = np.zeros((nq, len(cand)), np.float32)
    for wk, z in zip(w[:-1], zs):
        S += wk * z
    S += w[-1] * logn[None, :]
    t1 = sum(zs[:16]) if len(zs) >= 16 else sum(zs)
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
        X = np.concatenate([np.stack(feats, 2), stat_feats(lib, c, gidx, qlen, qlast, qhd)], 2)
        out.update(idx=gidx.astype(np.int32), X=X.astype(np.float32), S=ts)
        if true_prow is not None:
            out["y"] = (gidx == true_prow[:, None]).astype(np.float32)
        res[world] = out
    return res


GBM = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8)


def logit_to_post(L):
    """每查詢對前 K 名 logit 做 softmax（候選間互斥）。"""
    Z = L - L.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)
