# -*- coding: utf-8 -*-
"""matcher_m3 第三步：第二階段 LightGBM（多分塊訓練、可選額外特徵）、信心校準器，並在評估留出盤 E 上比較辨認率。
用法：python -u train_m3.py [--final 變體名] [--blocks 0,1,2,3]
變體（只用 A 世界訓練）：
  old      match2 原模型（K=100 以 3% 分塊訓練）直接套到 E 的新特徵（基本 34 欄）
  b34_1    基本 34 欄、只用分塊 0（等同原訓練量）
  b34_all  基本 34 欄、全部分塊
  f74_all  74 欄（含額外特徵）、全部分塊
  f74_big  74 欄、全部分塊、更多輪數與較大樹
--final 指定的變體會再做「依分塊的 OOF」與校準器，存 data：models3_<變體>.pkl。"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3lib import *  # noqa

import lightgbm as lgb

ap = argparse.ArgumentParser()
ap.add_argument("--final", default="")
ap.add_argument("--blocks", default="0,1,2,3")
ap.add_argument("--variants", default="old,b34_1,b34_all,f74_all")
ap.add_argument("--threads", type=int, default=5)
ap.add_argument("--tag", default="")
args = ap.parse_args()
BLK = [int(x) for x in args.blocks.split(",")]
GB = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=args.threads)
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


def load_set(b, worlds=("A",)):
    z = np.load(WORK / f"{PFX}{b}.npz")
    n = len(z["color"])
    col = np.broadcast_to(z["color"][:, None, None].astype(np.float32), (n, K, 1))
    d = dict(color=z["color"], prow=z["prow"], qi=z["qi_A"], rank_full=z["rank_full_x"], rank_t1=z["rank_t1_x"])
    for w in worlds:
        d[f"X_{w}"] = np.concatenate([z[f"Xb_{w}"], col, z[f"Xe_{w}"]], 2)
        d[f"y_{w}"] = z[f"y_{w}"]
        d[f"S_{w}"] = z[f"S_{w}"]
        d[f"idx_{w}"] = z[f"idx_{w}"]
    return d


def rank_of(L, y):
    o = np.argsort(-L, 1)
    ys = np.take_along_axis(y, o, 1)
    hit = ys.sum(1) > 0
    return np.where(hit, ys.argmax(1) + 1, 10 ** 6)


def fl(X, cols):
    return X[:, :, cols].reshape(-1, len(cols))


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


COLS = {"b34": list(range(34)), "f74": list(range(74)), "f100": list(range(100))}
VAR = {  # 名稱：(欄位組, 使用分塊, 參數覆寫, 輪數)
    "b34_1": ("b34", [0], {}, 300),
    "b34_all": ("b34", BLK, {}, 300),
    "f74_all": ("f74", BLK, {}, 300),
    "f74_big": ("f74", BLK, dict(num_leaves=63, learning_rate=0.05, min_data_in_leaf=100), 600),
    "f74_1": ("f74", [0], {}, 300),
    "f100_lr": ("f100", BLK, dict(objective="lambdarank", lambdarank_truncation_level=20), 300),
    "f100_lr2": ("f100", BLK, dict(objective="lambdarank", lambdarank_truncation_level=20, num_leaves=63, min_data_in_leaf=100, learning_rate=0.05), 500),
    "f100_lr_t60": ("f100", BLK, dict(objective="lambdarank", lambdarank_truncation_level=60), 300),
    "f100_lr_t5": ("f100", BLK, dict(objective="lambdarank", lambdarank_truncation_level=5), 300),
    "f100_lr_d": ("f100", BLK, dict(objective="lambdarank", lambdarank_truncation_level=20, learning_rate=0.03, feature_fraction=0.6), 600),
    "f74_lr": ("f74", BLK, dict(objective="lambdarank", lambdarank_truncation_level=20), 300),
    "b34_lr": ("b34", BLK, dict(objective="lambdarank", lambdarank_truncation_level=20), 300),
}


def fit(v, bl):
    cg, _, ov, nr = VAR[v]
    cols = COLS[cg]
    Xt = np.concatenate([tr[b]["X_A"][:, :, cols] for b in bl])
    yt = np.concatenate([tr[b]["y_A"] for b in bl])
    if ov.get("objective") == "lambdarank":
        keep = yt.sum(1) > 0
        Xt, yt = Xt[keep], yt[keep]
        ds = lgb.Dataset(Xt.reshape(-1, len(cols)), yt.reshape(-1), group=[K] * len(Xt))
    else:
        ds = lgb.Dataset(Xt.reshape(-1, len(cols)), yt.reshape(-1))
    n = len(Xt) * K
    del Xt
    return lgb.train(dict(GB, **ov), ds, num_boost_round=nr), cols, n

t0 = time.time()
E = load_set(E_BLK, ("A", "B") if args.final else ("A",))
tr = {b: load_set(b, ("A",)) for b in BLK}
log(f"載入完成：E {len(E['color']):,} 盤；分塊 {BLK}")
prof = pd.read_pickle(OLD_DATA / "tables.pkl")["prof"]
H = load_hold3()["H"]
He = H[H.blk == E_BLK].reset_index(drop=True)
lib_games = pd.Series(prof.n.values).groupby(prof.player_id.values).sum()
wq = 1.0 / He.player_id.map(lib_games).values[E["qi"]].astype(float)
ok = E["rank_full"] > 0
r_full, r_t1 = E["rank_full"], E["rank_t1"]


def rep(name, r):
    rr_ = r[ok]
    s = f"{name:14s} " + " ".join(f"top{t} {np.mean(rr_ <= t):.4f}" for t in (1, 5, 20, K))
    ww = wq[ok]
    s += "  | 玩家等權 " + " ".join(f"top{t} {np.sum(ww * (rr_ <= t)) / ww.sum():.4f}" for t in (1, 5, 20))
    out(s + f"  n={ok.sum()}")
    npr = None
    return s


out(f"===== E 評估留出盤（{ok.sum()} 盤，輪廓庫只扣 E）=====")
rep("T1 版", r_t1)
rep("第一階段線性", r_full)
E_L = {}
yA = E["y_A"]
for v in args.variants.split(","):
    if v == "old":
        mdl = pickle.load(open(M2D / "models.pkl", "rb"))
        bst = lgb.Booster(model_str=mdl["final"])
        L = bst.predict(fl(E["X_A"], COLS["b34"]), raw_score=True).reshape(-1, K)
    else:
        cg, bl, ov, nr = VAR[v]
        ts = time.time()
        bst, cols, nrows = fit(v, bl)
        L = bst.predict(fl(E["X_A"], cols), raw_score=True).reshape(-1, K)
        out(f"  [{v}] 訓練 {nrows:,} 列 × {len(cols)} 欄、{nr} 輪：{time.time() - ts:.0f} 秒")
        imp = bst.feature_importance("gain")
        out("  特徵重要度前 12：" + "、".join(f"{i}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:12]))
    E_L[v] = L
    rep(v, rank_of(L, yA))
np.savez(WORK / f"E_logits{args.tag}.npz", **E_L)

if args.final:
    v = args.final
    cg, bl, ov, nr = VAR[v]
    cols = COLS[cg]
    # 依分塊 OOF
    oof = {"A": {}}
    fb = []
    for k in bl:
        trn = [b for b in bl if b != k]
        m, _, _ = fit(v, trn)
        oof["A"][k] = m.predict(fl(tr[k]["X_A"], cols), raw_score=True).reshape(-1, K)
        zb = load_set(k, ("B",))
        LBk = m.predict(fl(zb["X_B"], cols), raw_score=True).reshape(-1, K)
        fb.append(cal_feats(LBk, zb["S_B"], zb["X_B"])[0])
        del zb
        out(f"  OOF 分塊 {k} 完成（{time.time() - t0:.0f} 秒）")
    final, _, _ = fit(v, bl)
    CAL_P = dict(objective="binary", learning_rate=0.05, num_leaves=8, min_data_in_leaf=50, verbose=-1, num_threads=args.threads, feature_fraction=0.9)
    fa, ya = [], []
    for k in bl:
        f_, o_ = cal_feats(oof["A"][k], tr[k]["S_A"], tr[k]["X_A"])
        fa.append(f_)
        ya.append(np.take_along_axis(tr[k]["y_A"], o_[:, :1], 1).ravel())
    fa, ya, fb = np.concatenate(fa), np.concatenate(ya), np.concatenate(fb)
    Xc = np.concatenate([fa, fb])
    yc = np.r_[ya, np.zeros(len(fb))]
    wc = np.r_[np.full(len(fa), 0.5 / len(fa)), np.full(len(fb), 0.5 / len(fb))] * len(Xc)
    cal = lgb.train(CAL_P, lgb.Dataset(Xc, yc, weight=wc), num_boost_round=150)
    LA = final.predict(fl(E["X_A"], cols), raw_score=True).reshape(-1, K)
    LB = final.predict(fl(E["X_B"], cols), raw_score=True).reshape(-1, K)
    rep(v + "_final", rank_of(LA, E["y_A"]))
    np.savez(WORK / f"E_final_logits_{v}{args.tag}.npz", LA=LA, LB=LB)
    fa_e, oa_e = cal_feats(LA, E["S_A"], E["X_A"])
    fb_e, _ = cal_feats(LB, E["S_B"], E["X_B"])
    ca, cb = cal.predict(fa_e), cal.predict(fb_e)
    ya_e = np.take_along_axis(E["y_A"], oa_e[:, :1], 1).ravel()
    out(f"\n校準器（E）：A 世界第一名正確率 {ya_e.mean():.4f}，平均 c {ca.mean():.4f}；B 世界平均 c {cb.mean():.4f}")
    for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        m_ = (ca >= lo) & (ca < hi)
        mb = (cb >= lo) & (cb < hi)
        out(f"  c ∈ [{lo:.1f},{hi:.1f})：A 世界 {m_.sum()} 盤正確率 {ya_e[m_].mean() if m_.sum() else float('nan'):.3f}；B 世界 {mb.sum()} 盤")
    # 可靠度（A 世界）：期望校準誤差
    bins = np.minimum((ca * 10).astype(int), 9)
    ece = sum(abs(ya_e[bins == i].mean() - ca[bins == i].mean()) * (bins == i).mean() for i in range(10) if (bins == i).any())
    brier = np.mean((ca - ya_e) ** 2)
    out(f"  A 世界 ECE {ece:.4f}、Brier {brier:.4f}")
    pickle.dump(dict(final=final.model_to_string(), cal=cal.model_to_string(), cols=cols, K=K, variant=v), open(WORK / f"models3_{v}{args.tag}.pkl", "wb"))
    np.savez(WORK / f"E_cal_{v}{args.tag}.npz", ca=ca, cb=cb, ya=ya_e)
(HERE / f"train_m3{args.tag}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
