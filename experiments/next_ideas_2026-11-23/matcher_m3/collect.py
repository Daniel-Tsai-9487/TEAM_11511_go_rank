# -*- coding: utf-8 -*-
"""matcher_m3 第二步：對一個分塊（0..NB-1 或 E=9）算第二階段候選特徵（A、B 兩個世界）。
輪廓庫只扣除該分塊本身（E 只扣 E）；階段一權重沿用 match2 的 models.pkl（以 3,000 盤擬合）。
用法：python -u collect.py <分塊代號> [--n 數量上限]
輸出：<GO_DATA_ROOT>\\m3_work\\col_<分塊>.npz"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3lib import *  # noqa

OLD = PROJECT / "experiments" / "train_overlap_2026-11-17"
sys.path.insert(0, str(OLD))
from tools_no_throttle import no_throttle

no_throttle()

ap = argparse.ArgumentParser()
ap.add_argument("blk", type=int)
ap.add_argument("--n", type=int, default=0)
args = ap.parse_args()

mdl = pickle.load(open(M2D / "models.pkl", "rb"))
W = mdl["W"]
lib = Lib3([args.blk])
H = load_hold3()["H"]
sel = np.flatnonzero(H.blk.values == args.blk)
if args.n:
    sel = sel[:args.n]
Hs = H.iloc[sel].reset_index(drop=True)
G, nt = {}, {}
for f in FAMS12:
    g = sparse.load_npz(WORK / f"G3_{f}.npz").tocsr()[sel].astype(np.float32)
    G[f] = g
    nt[f] = np.asarray(g.sum(1)).ravel().astype(np.float32)
log(f"分塊 {args.blk}：{len(Hs):,} 盤")
acc = {w: {k: [] for k in ("Xb", "Xe", "S", "y", "idx", "qi")} for w in ("A", "B")}
ex = {"rank_full": [], "rank_t1": [], "qi": []}
t0 = time.time()
for c in (0, 1):
    qi = np.flatnonzero(Hs.color.values == c)
    for s in range(0, len(qi), 500):
        q = qi[s:s + 500]
        r = topk_features(lib, FAMS12, G, nt, c, q, W[c], Hs.n_moves.values[q].astype(np.float64), Hs.last_own.values[q].astype(np.float64),
                          (Hs.hd.values[q] == 1).astype(np.float64), true_prow=Hs.prow.values[q], worlds=("A", "B"))
        for w in ("A", "B"):
            d = r[w]
            for k in ("Xb", "Xe", "S", "y", "idx"):
                acc[w][k].append(d[k])
            acc[w]["qi"].append(q)
        ex["rank_full"].append(r["A"]["rank_full"])
        ex["rank_t1"].append(r["A"]["rank_t1"])
        ex["qi"].append(q)
        if (s // 500) % 10 == 0:
            log(f"  執色 {c} {s + len(q)}/{len(qi)}（{time.time() - t0:.0f} 秒）")
out = {}
for w in ("A", "B"):
    for k, v in acc[w].items():
        out[f"{k}_{w}"] = np.concatenate(v)
for k, v in ex.items():
    out[f"{k}_x"] = np.concatenate(v)
out["color"] = Hs.color.values[out["qi_A"]]
out["prow"] = Hs.prow.values[out["qi_A"]]
out["hrow"] = sel[out["qi_A"]]
np.savez(WORK / f"{PFX}{args.blk}{'_n' + str(args.n) if args.n else ''}.npz", **out)
log(f"完成：A 世界真實輪廓在前 {K} 名 {out['y_A'].sum(1).mean():.3f}")
