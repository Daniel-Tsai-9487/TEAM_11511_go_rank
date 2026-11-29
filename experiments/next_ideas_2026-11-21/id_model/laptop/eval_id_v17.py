# -*- coding: utf-8 -*-
"""筆電端（id_model_laptop）：玩家辨認特徵對 v17 基準的本地評估（只用 CPU，8 執行緒內）。

基準改為 v17 = v14b 的 222 維 + match2 的 m2vs 11 維（233 維）。流程與 v17_build\\eval_v17_local.py 相同
（複本改寫，不改原檔）：玩家兩半交叉 5 次；成員 quad_b、LightGBM 3 種子、MLP 5 種子，三成員機率幾何平均；再與 KataGo bag 做
幾何加權（w 0.5，附 w 0.4）；τ 0.5、期望得分決策；成對差附玩家群集標準誤、各折符號、依盤數分層。

變體（--variants，逗號分隔；real 與 v17 兩個基準預設直接取 v17_build\\oof_v17.npz 的既有 OOF，不重跑；
      玩家分半與種子與原評估完全相同，所以成對比較有效；加 --refit-base 則重新擬合）：
  real        v14b（222 維）                                                          （基準，對照用）
  v17         real + m2vs（233 維）                                                    （基準，主要比較對象）
  v17_id20    v17 + id20（辨認模型題目層 20 維，opp20）= 253 維   「id20 加在 v17 上」 = 「id20 與 m2vs 同時」（同一個特徵集）
  id20_only   real + id20（242 維）：id20 取代 m2vs 的對照
  v17_idv1    v17 + idv1（T1 格式相容 11 維，權重 c = 對手方 pmax）= 244 維
  idv1_only   real + idv1（233 維）
  v17_id20v1  v17 + id20 + idv1（264 維）
每個變體的評估半邊另外評估「測試分布壓縮」版本（shA：逐維分位數對映到測試分布，依盤數分層；m2vs 與 id 特徵各自對映，
訓練半邊維持原樣）。這只涵蓋邊際位移，是樂觀上界（見 README_筆電端.md 的 π 位移一節）。
主要指標：對 v17 的成對差（採用門檻 +0.003 且 5 折至少 4 折為正）；同時附對 v14b（real）的成對差。
輸出：eval_id_v17{tag}.txt、oof_id_v17{tag}.npz（各變體各版本各次重複的三成員混合機率，float32，供之後疊加分析）、lower_bound{tag}.json。

用法：python -u eval_id_v17.py --feat ..\\id_feat_laptop_solo.npz --tag _laptop21min
      正式回傳後：--feat ..\\id_feat_solo.npz --tag _server（先由 build_id_feat.py 產生）
      --quick：1 次重複、GBM 1 種子、MLP 1 種子，冒煙測試用（不與正式結果混用，輸出加 _quick）。
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[4]
NXT = PROJECT / "experiments" / "next_ideas_2026-11-21"
V17B = NXT / "v17_build"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(PROJECT / "experiments" / "kg_seq_2026-11-17"))
sys.path.insert(0, str(V17B))
from tools_no_throttle import no_throttle

no_throttle()
sys.stdout.reconfigure(encoding="utf-8")
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from eval_v17_local import shift_map  # 複用 v17 的壓縮函式（import 不會執行主程式）
from katago_stack import clustered_diff, fit_add, player_splits
from layer_blend import geo, mlp_fit_predict, soft
from src.metric import GAIN, decide_expected

BAG = (DATA_ROOT / "runs" / "kg_bag" / "d64_e8_ens3")
DUMP = str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz")
M2FILE = NXT / "match2" / "data" / "opp_feat_m2.npz"
OOF17 = V17B / "oof_v17.npz"
GBM = dict(objective="multiclass", num_class=10, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8,
           learning_rate=0.05, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5, lambda_l2=10.0)
SIZES_LEVELS = (5, 10, 15, 20)
# 變體 → 接在 222 維後面的特徵區塊（依序）
SPEC = {"real": [], "v17": ["m2vs"], "v17_id20": ["m2vs", "id20"], "id20_only": ["id20"], "v17_idv1": ["m2vs", "idv1"],
        "idv1_only": ["idv1"], "v17_id20v1": ["m2vs", "id20", "idv1"]}
T0 = time.time()
LINES = []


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


def load_blocks(feat_path, qid, tq, sizes, st):
    """回傳 {區塊名: dict(orig=驗證題, shA=壓縮後驗證題)}，驗證題依 qid 對齊，測試題依 tq.question_id 對齊。"""
    blocks = {}
    of = np.load(M2FILE)
    assert (of["test_qid"].astype(str) == tq.question_id.astype(str).values).all()
    pos = {q: i for i, q in enumerate(of["val_qid"].astype(str))}
    Fv = of["val_m2vs"][[pos[q] for q in qid]].astype(np.float64)
    Ft = of["test_m2vs"].astype(np.float64)
    blocks["m2vs"] = dict(orig=Fv, shA=shift_map(Fv, sizes, Ft, st, "A"))
    idf = np.load(feat_path, allow_pickle=True)
    vpos = {q: i for i, q in enumerate(idf["val_qid"].astype(str))}
    tpos = {q: i for i, q in enumerate(idf["test_qid"].astype(str))}
    tq_ids = tq.question_id.astype(str).values
    assert set(vpos) >= set(qid), "辨認特徵檔缺少驗證題"
    assert set(tpos) >= set(tq_ids), "辨認特徵檔缺少測試題"
    for nm, key in (("id20", "opp20"), ("idv1", "v1")):
        Fv = idf[f"val_{key}"][[vpos[q] for q in qid]].astype(np.float64)
        Ft = idf[f"test_{key}"][[tpos[q] for q in tq_ids]].astype(np.float64)
        blocks[nm] = dict(orig=Fv, shA=shift_map(Fv, sizes, Ft, st, "A"))
        out(f"[{nm}] 驗證題各維均值（前 3 維）{np.round(Fv.mean(0)[:3], 4).tolist()}；測試題 {np.round(Ft.mean(0)[:3], 4).tolist()}；"
            f"驗證題無資料（全 0）{int((np.abs(Fv).sum(1) == 0).sum())} 題")
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=str(HERE.parent / "id_feat_laptop_solo.npz"))
    ap.add_argument("--variants", default="v17_id20,id20_only,v17_idv1")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--refit-base", action="store_true", help="重新擬合 real、v17（預設取 v17_build 的 OOF）")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    gs, ms = ((0,), (0,)) if args.quick else ((0, 1, 2), (0, 1, 2, 3, 4))
    reps = 1 if args.quick else args.repeats
    tag = args.tag + ("_quick" if args.quick else "")
    new = [v for v in args.variants.split(",") if v]
    for v in new:
        assert v in SPEC and v not in ("real", "v17"), v
    d = np.load(DUMP, allow_pickle=True)
    C, X, y, pid, sizes, fold = d["C"], d["X"], d["y"], d["pid"].astype(str), d["sizes"], d["fold"]
    qid = d["qid"].astype(str)
    bag_t = load_bag(qid, "tgt")
    tq = pd.read_pickle(PROJECT / "experiments" / "train_overlap_2026-11-17" / "data" / "tables.pkl")["test"]
    st = tq.num_games.values
    out(f"辨認特徵檔：{args.feat}")
    blocks = load_blocks(args.feat, qid, tq, sizes, st)

    fit_list = (["real", "v17"] if args.refit_base or args.quick else []) + new
    Xv = {}
    for v in fit_list:
        bl = SPEC[v]
        for ver in (("orig",) if v == "real" else ("orig", "shA")):
            Xv[(v, ver)] = np.concatenate([X] + [blocks[b][ver] for b in bl], 1)
        out(f"變體 {v}：特徵 {Xv[(v, 'orig')].shape[1]} 維（接 {bl or '無'}）")
    splits = player_splits(pid, reps)
    Pb = {k: [] for k in Xv}
    for r, halves in enumerate(splits):
        parts = {k: [np.zeros_like(C), np.zeros_like(C), np.zeros_like(C)] for k in Xv}
        for v in fit_list:
            vers = [k for k in Xv if k[0] == v]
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
        for k in Xv:
            Pb[k].append(geo(parts[k]))
        out(f"[{time.time() - T0:5.0f}s] 重複 {r + 1}/{reps} 完成")
    # 基準 OOF（real、v17 的 orig 與 m2vs 壓縮版）
    if not (args.refit_base or args.quick):
        z = np.load(OOF17)
        assert (z["y"] == y).all() and (z["pid"].astype(str) == pid).all() and (z["fold"] == fold).all(), "oof_v17.npz 的題序與 val_dump 不同"
        Pb[("real", "orig")] = list(z["real__orig"].astype(np.float64))
        Pb[("v17", "orig")] = list(z["m2vs__orig"].astype(np.float64))
        Pb[("v17", "shA")] = list(z["m2vs__shA"].astype(np.float64))
        out(f"基準 OOF 取自 {OOF17.name}（real、v17 的 orig 與 shA；{len(Pb[('real', 'orig')])} 次重複）")
    np.savez_compressed(HERE / f"oof_id_v17{tag}.npz", **{f"{k[0]}__{k[1]}": np.stack(Pb[k]).astype(np.float32) for k in Pb}, y=y, pid=pid, fold=fold, sizes=sizes)

    def score(Pl, tau=0.5):
        return np.mean([GAIN[decide_expected(soft(P, tau)), y] for P in Pl], 0)

    def combo(P, w):
        return norm((1 - w) * lg(P) + w * lg(bag_t))

    G = {}
    for k in Pb:
        for w in (0.5, 0.4):
            G[(k, w)] = score([combo(P, w) for P in Pb[k]])
    mix = {k: score(Pb[k]) for k in Pb}
    out(f"設定：玩家兩半交叉 {reps} 次；GBM {len(gs)} 種子、MLP {len(ms)} 種子；τ 0.5；標準誤為玩家群集；採用門檻 對 v17 成對差 >= +0.003 且 >= 4/5 折為正")
    out(f"基準：混合 real {mix[('real', 'orig')].mean():.4f}、v17 {mix[('v17', 'orig')].mean():.4f}；× bag w 0.5：real {G[(('real', 'orig'), 0.5)].mean():.4f}（v14b 記錄 0.7457）、"
        f"v17 {G[(('v17', 'orig'), 0.5)].mean():.4f}（v17 記錄 0.7601）；w 0.4：real {G[(('real', 'orig'), 0.4)].mean():.4f}、v17 {G[(('v17', 'orig'), 0.4)].mean():.4f}")

    def line(name, g1, g0, w):
        dm, se = clustered_diff(g1 - g0, pid)
        fl = [(g1 - g0)[fold == f].mean() for f in range(5)]
        ok = "達門檻" if (dm >= 0.003 and sum(x > 0 for x in fl) >= 4) else "未達門檻"
        return (f"{name}（w {w}）：{g1.mean():.4f}，成對差 {dm:+.4f} ± {se:.4f}；各折 " + " ".join(f"{x:+.4f}" for x in fl)
                + f"（{sum(x > 0 for x in fl)}/5 折為正；{ok}）；依盤數 " + " ".join(f"N{n} {(g1 - g0)[sizes == n].mean():+.4f}" for n in SIZES_LEVELS)), dm, se, fl

    summary = {}
    out("\n===== 一、各變體對 v17 的成對差（主要指標；驗證題原分布）=====")
    for v in ["v17"] + new:
        if v == "v17":
            continue
        d1, s1 = clustered_diff(mix[(v, "orig")] - mix[("v17", "orig")], pid)
        out(f"[{v}] 混合單獨 {mix[(v, 'orig')].mean():.4f}（對 v17 混合單獨 {d1:+.4f} ± {s1:.4f}）")
        for w in (0.5, 0.4):
            s, dm, se, fl = line("× bag 對 v17", G[((v, "orig"), w)], G[(("v17", "orig"), w)], w)
            out("   " + s)
            summary[f"{v}_vs_v17_w{w}"] = dict(diff=float(dm), se=float(se), folds=[float(x) for x in fl], score=float(G[((v, "orig"), w)].mean()))
    out("\n===== 二、各變體對 v14b（real）的成對差（附帶）=====")
    for v in ["v17"] + new:
        for w in (0.5, 0.4):
            s, dm, se, fl = line(f"[{v}] × bag 對 v14b", G[((v, "orig"), w)], G[(("real", "orig"), w)], w)
            out("   " + s)
            summary[f"{v}_vs_v14b_w{w}"] = dict(diff=float(dm), se=float(se), folds=[float(x) for x in fl], score=float(G[((v, "orig"), w)].mean()))
    if "id20_only" in new:
        out("\n===== 三、替換對照：id20 取代 m2vs（id20_only 對 v17；負值 = m2vs 較強）=====")
        for w in (0.5, 0.4):
            out("   " + line("id20_only 對 v17", G[(("id20_only", "orig"), w)], G[(("v17", "orig"), w)], w)[0])
    if "v17_id20" in new and "id20_only" in new:
        out("   疊加相對替換：v17_id20 對 id20_only（m2vs 在 id20 之上的邊際）")
        for w in (0.5, 0.4):
            out("   " + line("v17_id20 對 id20_only", G[(("v17_id20", "orig"), w)], G[(("id20_only", "orig"), w)], w)[0])
    out("\n===== 四、決策改變與玩家 bootstrap（以 w 0.5、對 v17）=====")
    players = np.unique(pid)
    idx = {p: np.flatnonzero(pid == p) for p in players}
    rng = np.random.default_rng(0)
    boots = [rng.choice(len(players), len(players)) for _ in range(1000)]
    for v in new:
        dd = G[((v, "orig"), 0.5)] - G[(("v17", "orig"), 0.5)]
        bs = [dd[np.concatenate([idx[players[i]] for i in b])].mean() for b in boots]
        ch = better = worse = 0
        for P0, P1 in zip(Pb[("v17", "orig")], Pb[(v, "orig")]):
            da, db = decide_expected(soft(combo(P0, 0.5), 0.5)), decide_expected(soft(combo(P1, 0.5), 0.5))
            m = da != db
            ch += int(m.sum())
            better += int((GAIN[db, y] > GAIN[da, y])[m].sum())
            worse += int((GAIN[db, y] < GAIN[da, y])[m].sum())
        n = len(Pb[(v, "orig")])
        out(f"[{v}] 對 v17：玩家為單位 bootstrap（1,000 次）95% 區間 {np.quantile(bs, .025):+.4f} 到 {np.quantile(bs, .975):+.4f}；"
            f"決策改變（每次重複平均）{ch / n:.0f} / 10,000 題，其中變高 {better / n:.0f}、變低 {worse / n:.0f}")
    out("\n===== 五、測試分布位移敏感性（訓練用驗證題原特徵，評估半邊的所有新特徵依測試分布逐維壓縮 shA；樂觀上界）=====")
    for v in new:
        for w in (0.5, 0.4):
            if ((v, "shA"), w) not in G:
                continue
            base = clustered_diff(G[((v, "orig"), w)] - G[(("v17", "orig"), w)], pid)[0]
            g1 = G[((v, "shA"), w)] - G[(("v17", "shA"), w)]
            dm, se = clustered_diff(g1, pid)
            fl = [g1[fold == f].mean() for f in range(5)]
            out(f"[{v} shA] w {w}：對（同樣壓縮的）v17 {dm:+.4f} ± {se:.4f}（原分布 {base:+.4f}，縮水 {1 - dm / base if base else float('nan'):.1%}）；各折 "
                + " ".join(f"{x:+.4f}" for x in fl) + f"（{sum(x > 0 for x in fl)}/5 折為正）")
            summary[f"{v}_vs_v17_shA_w{w}"] = dict(diff=float(dm), se=float(se), folds=[float(x) for x in fl])
    (HERE / f"eval_id_v17{tag}.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (HERE / f"lower_bound{tag}.json").write_text(json.dumps(dict(feat=str(args.feat), repeats=reps, summary=summary), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
