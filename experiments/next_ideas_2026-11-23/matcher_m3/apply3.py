# -*- coding: utf-8 -*-
"""matcher_m3：把 train_m3.py 訓練的模型（第二階段 + 校準器）套到驗證題與測試題的對手方逐盤（完整輪廓庫；驗證題排除目標玩家在對手執色的輪廓；
手數 / 最後一手 / 讓子輸入同 match2\\apply_opp.py）。可切成多份平行：--part i --nparts n，之後用 merge 合併。
輸出 data\\m3_<tag>_<NM>_p<i>.npz（idx, L, P, c, rows）；合併後 data\\m3_<tag>_<NM>.npz（欄位同 match2 的 m2_VOPP.npz）。
用法：python -u apply3.py <模型 pkl> <tag> <VOPP|TOPP> --part i --nparts n ；python -u apply3.py merge <tag> <VOPP|TOPP> <nparts>"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3lib import *  # noqa

OUTD = HERE / "data"
OUTD.mkdir(exist_ok=True)
TOPN = 10


def load_G(nm, f):
    if f in NEWF:
        return sparse.load_npz(M2D / "fam" / f"G_{nm}_{f}.npz").tocsr(), np.load(M2D / "fam" / f"ntot_{nm}_{f}.npy")
    return sparse.load_npz(OPP_DATA / f"G_{nm}_{f}.npz").tocsr(), np.load(OPP_DATA / f"ntot_{nm}.npz")[f]


def cal_feats(L, S, X):
    o = np.argsort(-L, 1)
    Ls = np.take_along_axis(L, o, 1)
    P = logit_to_post(Ls)
    Ss = np.take_along_axis(S, o, 1)
    t1 = o[:, 0]
    rr = np.arange(len(L))
    ln_top = X[rr, t1, 24]
    return np.stack([Ls[:, 0], Ls[:, 0] - Ls[:, 1], P[:, 0], P[:, :5].sum(1), Ss[:, 0], Ss[:, 0] - Ss[:, 1], ln_top, X[:, 0, 33], Ls[:, 1],
                     -(P * np.log(P + 1e-12)).sum(1)], 1), o


def build_qinfo(nm):
    from src.config import CACHE_DIR, TEST_DIR
    from src.data import read_questions
    from src.go import parse_sgf, sgf_handicap
    ms = pd.read_pickle(OPP_DATA / "meta_sets.pkl")
    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    vq, prof = tabs["val"], tabs["prof"]
    key_of = {(p, c): i for i, (p, c) in enumerate(zip(prof.player_id.values, prof.color.values))}
    if nm == "VOPP":
        off = np.load(CACHE_DIR / "offsets.npy")
        cl = np.load(CACHE_DIR / "colors.npy", mmap_mode="r")
        hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
        vg_gid, vg_q = ms["vg_gid"], ms["vg_q"]
        ocol = 1 - vq.color.values[vg_q]
        last = np.asarray(cl[off[1:][vg_gid] - 1]).astype(np.int64)
        excl = np.array([key_of.get((p, c), -1) for p, c in zip(vq.player_id.values[vg_q], ocol)])
        return dict(color=ocol, excl=excl, qlen=np.diff(off)[vg_gid], qlast=(last == ocol).astype(np.float64), qhd=(hd[vg_gid] == 1).astype(np.float64))
    _, tg = read_questions([TEST_DIR / "rank_prediction_test_public.csv", TEST_DIR / "rank_prediction_test_private.csv"])
    tct = ms["tct"]
    lt, lastt, hdt = np.zeros(len(tg)), np.zeros(len(tg)), np.zeros(len(tg))
    for i, s in enumerate(tg.sgf.values):
        m, c, _ = parse_sgf(s)
        lt[i], lastt[i], hdt[i] = len(m), c[-1] if len(c) else -1, sgf_handicap(s)
    ocol = 1 - tct
    return dict(color=ocol, excl=np.full(len(tg), -1), qlen=lt, qlast=(lastt == ocol).astype(np.float64), qhd=(hdt == 1).astype(np.float64))


def main():
    if sys.argv[1] == "merge":
        _, _, tag, nm, npt = sys.argv
        parts = [np.load(OUTD / f"m3_{tag}_{nm}_p{i}.npz") for i in range(int(npt))]
        n = sum(len(p["rows"]) for p in parts)
        res = {}
        for k in ("idx", "L", "P", "c"):
            a = np.zeros((n,) + parts[0][k].shape[1:], parts[0][k].dtype)
            for p in parts:
                a[p["rows"]] = p[k]
            res[k] = a
        np.savez(OUTD / f"m3_{tag}_{nm}.npz", **res)
        print("合併完成", nm, n)
        return
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tag")
    ap.add_argument("nm")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    mdl = pickle.load(open(a.model, "rb"))
    final, cal, cols = lgb.Booster(model_str=mdl["final"]), lgb.Booster(model_str=mdl["cal"]), mdl["cols"]
    W = pickle.load(open(M2D / "models.pkl", "rb"))["W"]
    lib = Lib3([])
    qinfo = build_qinfo(a.nm)
    G, nt = {}, {}
    for f in FAMS12:
        G[f], nt[f] = load_G(a.nm, f)
        G[f] = G[f].astype(np.float32)
    n = len(qinfo["color"])
    rows = np.array_split(np.arange(n), a.nparts)[a.part]
    res = dict(idx=np.full((len(rows), TOPN), -1, np.int32), L=np.full((len(rows), TOPN), -np.inf, np.float32), P=np.zeros((len(rows), TOPN), np.float32),
               c=np.zeros(len(rows), np.float32), rows=rows)
    t0 = time.time()
    for c in (0, 1):
        qi = rows[qinfo["color"][rows] == c]
        pos = np.searchsorted(rows, qi)
        for s in range(0, len(qi), 500):
            q = qi[s:s + 500]
            r = topk_features(lib, FAMS12, G, nt, c, q, W[c], qinfo["qlen"][q], qinfo["qlast"][q], qinfo["qhd"][q], excl=qinfo["excl"][q])["A"]
            X = np.concatenate([r["Xb"], np.full(r["Xb"].shape[:2] + (1,), c, np.float32), r["Xe"]], 2)
            L = final.predict(X[:, :, cols].reshape(-1, len(cols)), raw_score=True).reshape(len(q), K)
            F, o = cal_feats(L, r["S"], X)
            cc = cal.predict(F)
            oo = o[:, :TOPN]
            pp = pos[s:s + 500]
            res["idx"][pp] = np.take_along_axis(r["idx"], oo, 1)
            res["L"][pp] = np.take_along_axis(L, oo, 1)
            res["P"][pp] = np.take_along_axis(logit_to_post(L), oo, 1)
            res["c"][pp] = cc
            if (s // 500) % 20 == 0:
                log(f"  {a.nm} part{a.part} 執色 {c}：{s + len(q)}/{len(qi)}（{time.time() - t0:.0f} 秒）")
    np.savez(OUTD / f"m3_{a.tag}_{a.nm}_p{a.part}.npz", **res)
    log("完成")


if __name__ == "__main__":
    main()
