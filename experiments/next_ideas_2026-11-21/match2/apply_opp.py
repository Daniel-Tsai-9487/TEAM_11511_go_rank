# -*- coding: utf-8 -*-
"""match2 第五步：把兩階段辨認器套到驗證題與測試題的「對手方」逐盤（完整輪廓，不扣留出盤）。

驗證題：候選排除該題目標玩家在「對手執色」的輪廓（excl，與 T1 相同），這是唯一洩漏通道的處理；
  另外驗證題的這一盤本身在訓練庫中屬於目標玩家（執色相反）的輪廓，不在對手輪廓內，所以不需再扣。
輸出 data/m2_VOPP.npz、data/m2_TOPP.npz：每盤前 10 名候選（全域輪廓列號）、兩階段 logit、前 K 內 softmax 機率、
  信心 c（校準器）、第一階段線性前 3 名（含先驗/不含先驗各自的第一名與 softmax 機率，供對照）。
用法：python -u apply_opp.py [VOPP|TOPP ...]
"""
import os
import pickle
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2 import *  # noqa
from src.config import CACHE_DIR, TEST_DIR
from src.data import read_questions
from src.go import parse_sgf, sgf_handicap

torch.set_num_threads(8)
TOPN = 10


def load_old_G(nm, f):
    G = sparse.load_npz(OPP_DATA / f"G_{nm}_{f}.npz").tocsr()
    nt = np.load(OPP_DATA / f"ntot_{nm}.npz")[f]
    return G, nt


def load_G(nm, f):
    if f in NEWF:
        return sparse.load_npz(DATA / "fam" / f"G_{nm}_{f}.npz").tocsr(), np.load(DATA / "fam" / f"ntot_{nm}_{f}.npy")
    return load_old_G(nm, f)


def cal_feats(L, S, X, nfam):
    o = np.argsort(-L, 1)
    Ls = np.take_along_axis(L, o, 1)
    P = logit_to_post(Ls)
    Ss = np.take_along_axis(S, o, 1)
    t1 = o[:, 0]
    rr = np.arange(len(L))
    ln_top = X[rr, t1, 2 * nfam]
    return np.stack([Ls[:, 0], Ls[:, 0] - Ls[:, 1], P[:, 0], P[:, :5].sum(1), Ss[:, 0], Ss[:, 0] - Ss[:, 1], ln_top, X[:, 0, -1], Ls[:, 1], -(P * np.log(P + 1e-12)).sum(1)], 1), o, P


def run(nm, lib, mdl, qinfo):
    """qinfo：dict(color=對手執色, excl=排除輪廓列號, qlen, qlast, qhd)。"""
    W, final, cal = mdl["W"], mdl["final"], mdl["cal"]
    G, nt = {}, {}
    for f in FAMS12:
        G[f], nt[f] = load_G(nm, f)
        G[f] = G[f].astype(np.float32)
    n = len(qinfo["color"])
    res = dict(idx=np.full((n, TOPN), -1, np.int32), L=np.full((n, TOPN), -np.inf, np.float32), P=np.zeros((n, TOPN), np.float32),
               c=np.zeros(n, np.float32), s1_idx=np.full((n, 3), -1, np.int32), s1_p=np.zeros((n, 3), np.float32),
               s0_idx=np.full((n, 3), -1, np.int32), s0_p=np.zeros((n, 3), np.float32))
    nfam = len(FAMS12)
    t0 = time.time()
    for c in (0, 1):
        qi = np.flatnonzero(qinfo["color"] == c)
        cand = lib.cand[c]
        loc = np.full(len(lib.prof), -1)
        loc[cand] = np.arange(len(cand))
        logn = np.log(np.maximum(lib.n[cand], 1)).astype(np.float32)
        for s in range(0, len(qi), 500):
            q = qi[s:s + 500]
            r = topk_features(lib, FAMS12, G, nt, c, q, W[c], qinfo["qlen"][q].astype(np.float64), qinfo["qlast"][q].astype(np.float64),
                              qinfo["qhd"][q].astype(np.float64), excl=qinfo["excl"][q])["A"]
            X = np.concatenate([r["X"], np.full(r["X"].shape[:2] + (1,), c, np.float32)], 2)
            L = final.predict(X.reshape(-1, X.shape[2]), raw_score=True).reshape(len(q), K)
            F, o, P = cal_feats(L, r["S"], X, nfam)
            cc = cal.predict(F)
            oo = o[:, :TOPN]
            res["idx"][q] = np.take_along_axis(r["idx"], oo, 1)
            res["L"][q] = np.take_along_axis(L, oo, 1)
            res["P"][q] = np.take_along_axis(P, np.argsort(-L, 1)[:, :TOPN], 1) if False else np.take_along_axis(logit_to_post(L), oo, 1)
            res["c"][q] = cc
            # 第一階段線性（含先驗）前 3 名與全池 softmax 機率不易取得，這裡以前 K 名內的 softmax 近似（S 已降序）
            Sx = r["S"]
            p1 = logit_to_post(Sx)
            res["s1_idx"][q] = r["idx"][:, :3]
            res["s1_p"][q] = p1[:, :3]
            # 去除先驗的線性分數：S - w_logn * logn
            Sn = Sx - W[c][-1] * X[:, :, 2 * nfam]
            o0 = np.argsort(-Sn, 1)[:, :3]
            res["s0_idx"][q] = np.take_along_axis(r["idx"], o0, 1)
            res["s0_p"][q] = np.take_along_axis(logit_to_post(Sn), o0, 1)
        log(f"{nm} 執色 {c}：{len(qi)} 盤（{time.time() - t0:.0f} 秒）")
    np.savez(DATA / f"m2_{nm}.npz", **res)


def main():
    names = sys.argv[1:] or ["VOPP", "TOPP"]
    mdl = pickle.load(open(DATA / "models.pkl", "rb"))
    mdl["final"] = lgb.Booster(model_str=mdl["final"])
    mdl["cal"] = lgb.Booster(model_str=mdl["cal"])
    lib = make_lib(False)
    ms = pd.read_pickle(OPP_DATA / "meta_sets.pkl")
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    vq = tabs["val"]
    prof = tabs["prof"]
    pcol = prof.color.values
    key_of = {(p, c): i for i, (p, c) in enumerate(zip(prof.player_id.values, pcol))}
    if "VOPP" in names:
        off = np.load(CACHE_DIR / "offsets.npy")
        cl = np.load(CACHE_DIR / "colors.npy", mmap_mode="r")
        hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
        meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["color", "n_moves"]]
        vg_gid, vg_q = ms["vg_gid"], ms["vg_q"]
        tcol = vq.color.values[vg_q]
        ocol = 1 - tcol
        last = np.asarray(cl[off[1:][vg_gid] - 1]).astype(np.int64)
        excl = np.array([key_of.get((p, c), -1) for p, c in zip(vq.player_id.values[vg_q], ocol)])
        qinfo = dict(color=ocol, excl=excl, qlen=np.diff(off)[vg_gid], qlast=(last == ocol).astype(np.float64), qhd=(hd[vg_gid] == 1).astype(np.float64))
        run("VOPP", lib, mdl, qinfo)
    if "TOPP" in names:
        _, tg = read_questions([TEST_DIR / "rank_prediction_test_public.csv", TEST_DIR / "rank_prediction_test_private.csv"])
        tct = ms["tct"]
        lt, lastt, hdt = np.zeros(len(tg)), np.zeros(len(tg)), np.zeros(len(tg))
        for i, s in enumerate(tg.sgf.values):
            m, c, _ = parse_sgf(s)
            lt[i], lastt[i], hdt[i] = len(m), c[-1] if len(c) else -1, sgf_handicap(s)
        ocol = 1 - tct
        qinfo = dict(color=ocol, excl=np.full(len(tg), -1), qlen=lt, qlast=(lastt == ocol).astype(np.float64), qhd=(hdt == 1).astype(np.float64))
        run("TOPP", lib, mdl, qinfo)


if __name__ == "__main__":
    main()
