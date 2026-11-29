# -*- coding: utf-8 -*-
"""T1 第一步：逐盤記號矩陣（只用 CPU、單一行程）。

沿用 experiments/train_overlap_2026-11-17/build_profiles.py 的記號定義（直接 import 其 tokens），
但這次要「對手那一方」的記號，以及逐盤（不加總）的記號矩陣：
  CAL：2,000 個純驗證題的本人方逐盤記號（A/B 世界校準用：已知本人在不在庫）
  VOPP：全部驗證題（HD 0、1 的盤）的對手方逐盤記號
  TOPP：全部測試題（約 1 萬盤）的對手方逐盤記號
欄位編號必須與舊資料夾 data/P_<族>.npz 一致：詞彙表 u = 全體（訓練 100 萬盤 + 測試 1 萬盤）本人方記號的 np.unique。
對手方記號若不在詞彙表（輪廓從沒出現過）就丟掉，只記總數 ntot。
同時檢查：訓練盤之間、測試盤與訓練盤之間有沒有逐手完全相同的棋局（洩漏檢查）。
輸出 data/：G_<集合>_<族>.npz、ntot_<集合>.npz、meta_sets.pkl、vocab_<族>.npy（詞彙表，供之後使用）。
用法：python -u build_opp.py
"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD = PROJECT / "experiments" / "train_overlap_2026-11-17"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OLD))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import pandas as pd
from scipy import sparse

import build_profiles as bp  # 只用 tokens / extract_train / FAMILIES / L（模組載入時不執行 main）
from src.config import CACHE_DIR, TEST_DIR
from src.data import read_questions
from src.go import parse_sgf

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
OLD_DATA = OLD / "data"
T0 = time.time()
L = bp.L


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def main():
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["player_id", "rank_id", "color", "n_moves"]]
    hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
    M, C, lens, last = bp.extract_train()
    tc_train = meta.color.values.astype(np.int8)
    log(f"訓練棋步抽出 {M.shape}")

    # 測試題（與 build_profiles 同一順序）
    test, tg = read_questions([bp.TEST_DIR / "rank_prediction_test_public.csv", bp.TEST_DIR / "rank_prediction_test_private.csv"])
    nt = len(tg)
    MT = np.full((nt, L), -1, np.int16)
    CT = np.full((nt, L), -1, np.int8)
    for i, s in enumerate(tg.sgf.values):
        m, c, _ = parse_sgf(s)
        k = min(L, len(m))
        MT[i, :k], CT[i, :k] = m[:k], c[:k]
    tct = tg.color.values.astype(np.int8)
    qids = test.question_id.values
    qrow_t = tg.question_id.map({x: i for i, x in enumerate(qids)}).values
    log(f"測試 {nt:,} 盤")

    tabs = pd.read_pickle(OLD_DATA / "tables.pkl")
    vq, prof = tabs["val"], tabs["prof"]
    # 驗證題逐盤表（只留 HD 0、1 的盤）
    vg_q, vg_gid = [], []
    for i, g in enumerate(vq.gids.values):
        g = np.asarray(g, np.int64)
        g = g[hd[g] <= 1]
        vg_q.append(np.full(len(g), i))
        vg_gid.append(g)
    vg_q, vg_gid = np.concatenate(vg_q), np.concatenate(vg_gid)
    log(f"驗證題逐盤（HD<=1）{len(vg_gid):,} 盤")

    # 洩漏檢查：逐手完全相同的棋局
    rng_vec = np.random.default_rng(12345).integers(1, 2 ** 62, size=L, dtype=np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        h_tr = ((M.astype(np.int64) + 2).astype(np.uint64) * rng_vec[None, :]).sum(1)
        h_te = ((MT.astype(np.int64) + 2).astype(np.uint64) * rng_vec[None, :]).sum(1)
    n_dup_tr = len(h_tr) - len(np.unique(h_tr))
    n_te_in_tr = int(np.isin(h_te, h_tr).sum())
    log(f"洩漏檢查：訓練 100 萬盤前 {L} 手完全相同的重複盤 {n_dup_tr:,}；測試盤與訓練盤前 {L} 手完全相同的 {n_te_in_tr:,} 盤")
    del h_tr, h_te

    # 校準集：2,000 個純驗證題的本人方逐盤
    rng = np.random.default_rng(0)
    pure_idx = np.flatnonzero(vq.pure.values)
    cal_q = np.sort(rng.choice(pure_idx, 2000, replace=False))
    cal_mask = np.isin(vg_q, cal_q)
    cal_gid, cal_qi = vg_gid[cal_mask], vg_q[cal_mask]
    log(f"校準集 {len(cal_q)} 題、{len(cal_gid):,} 盤")

    sets = {
        "CAL": dict(M=M[cal_gid], C=C[cal_gid], tc=tc_train[cal_gid]),             # 本人方
        "VOPP": dict(M=M[vg_gid], C=C[vg_gid], tc=(1 - tc_train[vg_gid]).astype(np.int8)),  # 對手方
        "TOPP": dict(M=MT, C=CT, tc=(1 - tct).astype(np.int8)),                    # 對手方
    }
    pd.to_pickle(dict(cal_q=cal_q, cal_gid=cal_gid, cal_qi=cal_qi, vg_q=vg_q, vg_gid=vg_gid, qrow_t=qrow_t, tct=tct,
                      n_dup_tr=n_dup_tr, n_te_in_tr=n_te_in_tr), DATA / "meta_sets.pkl")

    MA = np.concatenate([M, MT])
    CA = np.concatenate([C, CT])
    TCA = np.concatenate([tc_train, tct])
    NG = len(MA)
    del M, C
    ntot = {k: {} for k in sets}
    for fam in bp.FAMILIES:
        # 詞彙表：全體本人方記號
        us = []
        for s in range(0, NG, 100_000):
            e = min(NG, s + 100_000)
            _, c_ = bp.tokens(MA[s:e], CA[s:e], TCA[s:e], fam)
            us.append(np.unique(c_))
        u = np.unique(np.concatenate(us))
        del us
        np.save(DATA / f"vocab_{fam}.npy", u)
        Vn = len(u)
        P = sparse.load_npz(OLD_DATA / f"P_{fam}.npz")
        assert P.shape[1] == Vn, (fam, P.shape, Vn)
        for nm, S in sets.items():
            rows, codes = [], []
            for s in range(0, len(S["M"]), 100_000):
                e = min(len(S["M"]), s + 100_000)
                r_, c_ = bp.tokens(S["M"][s:e], S["C"][s:e], S["tc"][s:e], fam)
                rows.append(r_ + s)
                codes.append(c_)
            rows, codes = np.concatenate(rows), np.concatenate(codes)
            n_rows = len(S["M"])
            ntot[nm][fam] = np.bincount(rows, minlength=n_rows).astype(np.float32)
            j = np.searchsorted(u, codes)
            jc = np.minimum(j, Vn - 1)
            ok = u[jc] == codes
            G = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32), (rows[ok].astype(np.int32), jc[ok].astype(np.int32))), shape=(n_rows, Vn))
            G.sum_duplicates()
            sparse.save_npz(DATA / f"G_{nm}_{fam}.npz", G)
            frac = ok.mean() if len(ok) else 0.0
            msg = f"{fam} {nm}：{n_rows:,} 盤、每盤 {len(codes) / n_rows:.1f} 記號、在詞彙表內 {frac:.3f}"
            if nm == "CAL":
                # 欄位對齊檢查：逐盤加總應等於舊資料夾的 QV 列
                QV = sparse.load_npz(OLD_DATA / f"QV_{fam}.npz").tocsr()
                A = sparse.csr_matrix((np.ones(len(cal_qi)), (np.searchsorted(cal_q, cal_qi), np.arange(len(cal_qi)))), shape=(len(cal_q), n_rows))
                D = (A @ G) - QV[cal_q]
                msg += f"；與舊 QV 逐題差的最大絕對值 {np.abs(D).max() if D.nnz else 0.0}"
            log(msg)
        del u, P
    for nm in sets:
        np.savez(DATA / f"ntot_{nm}.npz", **ntot[nm])
    log("完成")


if __name__ == "__main__":
    main()
