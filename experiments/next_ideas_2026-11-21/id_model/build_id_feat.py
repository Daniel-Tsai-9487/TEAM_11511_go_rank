# -*- coding: utf-8 -*-
"""筆電端接手腳本（只用 CPU）：把伺服器傳回的 id_val.npz、id_test.npz 轉成題目層特徵 id_feat_<模式>.npz。

特徵（對手方 = O，來自「辨認每盤對手是庫中哪位玩家」的後驗）：
  opp20（每題 20 維）
    0-9   各盤對手方「後驗等級分布」(完整 8,007 維後驗依庫中已知等級加權的 10 維) 以信心 w = pmax 加權的平均（Σ w·分布 / Σ w；Σ w 太小時改用等權平均）
    10    各盤期望等級（0 = D … 9 = 6D）的平均
    11    各盤期望等級以 w 加權的平均
    12    各盤期望等級的標準差（對手群的分散程度）
    13    平均 pmax（對手方後驗最大機率）
    14    平均後驗熵 / ln(8007)
    15    高信心盤數（pmax >= 0.5）
    16    極高信心盤數（pmax >= 0.9）
    17    最大的 pmax
    18    平均 pmax^3（銳化的信心）
    19    平均「等級分布」熵 / ln(10)
  v1 / v2 / v3（T1 的 11 維格式相容版，權重 w = c、c·1[c>=0.5]、c^3，c = 對手方 pmax；
    10 維 = Σ_盤 w·1[第一名候選的庫中等級 = k] / 盤數，第 11 維 = Σ_盤 w / 盤數；與 opp_match/build_opp_feat.py 同定義，可直接替換 opp_feat.npz 的 val_v1…）
  tgt12（每題 12 維）：目標方（T）後驗的等級分布平均（10）、期望等級平均、平均 pmax。驗證題的 T 已被遮罩（模擬測試題 T 不在庫），
    但辨認模型仍見過 T 的其他棋局，所以驗證題的 tgt 特徵比測試題樂觀，只供參考，不建議用來決定採用與否。
  tgthead10：目標方的等級輔助頭機率平均（同上，驗證題樂觀）。
模式：--mode solo（預設，辨認時看不到另一方的棋，沒有 T 資訊外洩）或 full（雙方都看得到；驗證題對手方的後驗可能帶有 T 的資訊，見 README）。
驗證題沿用 val_q.pkl 的題序與 gids，只用 HD 0、1 的盤（與 T1 相同）；測試題依 id_test.npz 的題序。兩者都存題號（val_qid、test_qid），評估時依題號對齊。
用法：python -u build_id_feat.py --result <含 id_val.npz 與 id_test.npz 的資料夾> [--mode solo] [--out id_feat_solo.npz]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from src.config import DATA_ROOT  # noqa: E402
DATA = DATA_ROOT / "server_bundles" / "id_model" / "id_model_bundle" / "data"
NP = 8007
OPP20 = ["rd_w_D", "rd_w_C", "rd_w_B", "rd_w_A", "rd_w_1D", "rd_w_2D", "rd_w_3D", "rd_w_4D", "rd_w_5D", "rd_w_6D", "rexp_mean", "rexp_wmean",
         "rexp_std", "pmax_mean", "ent_mean", "n_pmax_ge_0.5", "n_pmax_ge_0.9", "pmax_max", "pmax3_mean", "rank_ent_mean"]
TGT12 = [f"tgt_rd_{x}" for x in ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")] + ["tgt_rexp_mean", "tgt_pmax_mean"]


def game_stats(z, mode, side, prank):
    """每盤統計：rdist (n,10)、pmax、ent、rexp、第一名候選的庫中等級、等級分布熵、rankhead。"""
    p = f"{side}_{mode}_"
    rd = z[p + "rdist"].astype(np.float64)
    pm = z[p + "pmax"].astype(np.float64)
    ent = z[p + "ent"].astype(np.float64)
    r1 = prank[z[p + "top_id"][:, 0].astype(np.int64)]
    rexp = rd @ np.arange(10)
    rent = -(rd * np.log(np.clip(rd, 1e-12, None))).sum(1)
    return dict(rd=rd, pm=pm, ent=ent, rexp=rexp, r1=r1, rent=rent, head=z[p + "rankhead"].astype(np.float64))


def per_question(groups, st_opp, st_tgt, nq):
    """groups：長度 nq 的 list，每項為該題的盤在 st_* 中的列號（int array）。"""
    opp = np.zeros((nq, 20))
    tgt = np.zeros((nq, 12))
    head = np.zeros((nq, 10))
    v = {k: np.zeros((nq, 11)) for k in ("v1", "v2", "v3")}
    ngames = np.zeros(nq, np.int32)
    for i, ix in enumerate(groups):
        n = len(ix)
        ngames[i] = n
        if n == 0:
            continue
        o = {k: a[ix] for k, a in st_opp.items()}
        w = o["pm"]
        sw = w.sum()
        opp[i, :10] = (w[:, None] * o["rd"]).sum(0) / sw if sw > 1e-9 else o["rd"].mean(0)
        opp[i, 10] = o["rexp"].mean()
        opp[i, 11] = (w * o["rexp"]).sum() / sw if sw > 1e-9 else o["rexp"].mean()
        opp[i, 12] = o["rexp"].std()
        opp[i, 13] = o["pm"].mean()
        opp[i, 14] = o["ent"].mean() / np.log(NP)
        opp[i, 15] = (o["pm"] >= 0.5).sum()
        opp[i, 16] = (o["pm"] >= 0.9).sum()
        opp[i, 17] = o["pm"].max()
        opp[i, 18] = (o["pm"] ** 3).mean()
        opp[i, 19] = o["rent"].mean() / np.log(10)
        for nm, ww in (("v1", o["pm"]), ("v2", o["pm"] * (o["pm"] >= 0.5)), ("v3", o["pm"] ** 3)):
            np.add.at(v[nm][i], o["r1"], ww)
            v[nm][i, 10] = ww.sum()
            v[nm][i] /= n
        t = {k: a[ix] for k, a in st_tgt.items()}
        tgt[i, :10] = t["rd"].mean(0)
        tgt[i, 10] = t["rexp"].mean()
        tgt[i, 11] = t["pm"].mean()
        head[i] = t["head"].mean(0)
    return opp, tgt, head, v, ngames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="含 id_val.npz 與 id_test.npz 的資料夾")
    ap.add_argument("--data", default=str(DATA), help="含 games.npz、players.npz、val_q.pkl 的資料夾（伺服器任務包的 data）")
    ap.add_argument("--mode", default="solo", choices=["solo", "full"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res, data = Path(args.result), Path(args.data)
    out = Path(args.out) if args.out else HERE / f"id_feat_{args.mode}.npz"
    prank = np.load(data / "players.npz")["player_rank"].astype(np.int64)
    hd = np.load(data / "games.npz")["hd"]
    vq = pd.read_pickle(data / "val_q.pkl")
    zv, zt = np.load(res / "id_val.npz"), np.load(res / "id_test.npz")
    stv_o, stv_t = game_stats(zv, args.mode, "opp", prank), game_stats(zv, args.mode, "tgt", prank)
    stt_o, stt_t = game_stats(zt, args.mode, "opp", prank), game_stats(zt, args.mode, "tgt", prank)
    row_of = {int(g): i for i, g in enumerate(zv["gid"])}
    groups_v, missing = [], 0
    for gids in vq.gids.values:
        ix = []
        for g in np.asarray(gids, np.int64):
            if hd[g] <= 1:
                if int(g) in row_of:
                    ix.append(row_of[int(g)])
                else:
                    missing += 1
        groups_v.append(np.array(ix, np.int64))
    qid_t = zt["question_id"].astype(str)
    uq, first = np.unique(qid_t, return_index=True)
    uq = uq[np.argsort(first)]
    pos = {q: i for i, q in enumerate(uq)}
    gl = [[] for _ in uq]
    for i, q in enumerate(qid_t):
        gl[pos[q]].append(i)
    groups_t = [np.array(x, np.int64) for x in gl]
    ov, tv, hv, vv, nv = per_question(groups_v, stv_o, stv_t, len(vq))
    ot, tt, ht, vt, nt = per_question(groups_t, stt_o, stt_t, len(uq))
    np.savez(out, val_opp20=ov.astype(np.float32), test_opp20=ot.astype(np.float32), val_tgt12=tv.astype(np.float32), test_tgt12=tt.astype(np.float32),
             val_tgthead10=hv.astype(np.float32), test_tgthead10=ht.astype(np.float32),
             **{f"val_{k}": a.astype(np.float32) for k, a in vv.items()}, **{f"test_{k}": a.astype(np.float32) for k, a in vt.items()},
             val_qid=vq.question_id.values.astype(str), test_qid=uq, val_ngames=nv, test_ngames=nt, names_opp20=np.array(OPP20), names_tgt12=np.array(TGT12),
             mode=args.mode)
    print(f"寫入 {out}")
    print(f"驗證題 {len(vq)} 題：有結果的盤數中位數 {int(np.median(nv))}（沒有結果的 HD<=1 盤 {missing}；未覆蓋的題 {int((nv == 0).sum())}）")
    print(f"測試題 {len(uq)} 題：盤數中位數 {int(np.median(nt))}")
    for nm, a_v, a_t in (("opp20", ov, ot), ("v1", vv["v1"], vt["v1"])):
        print(f"[{nm}] 驗證題平均 {np.round(a_v.mean(0), 3).tolist()}")
        print(f"[{nm}] 測試題平均 {np.round(a_t.mean(0), 3).tolist()}")
    print(f"對手方 pmax 平均：驗證題 {opp_mean(ov):.4f}、測試題 {opp_mean(ot):.4f}（測試/驗證 = {opp_mean(ot) / max(opp_mean(ov), 1e-9):.2f}；T1 的高信心比對率比值 0.76 到 0.93）")


def opp_mean(o):
    return float(o[:, 13].mean())


if __name__ == "__main__":
    main()
