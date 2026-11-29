# -*- coding: utf-8 -*-
"""match2 第三步：新增 4 個記號族（長前綴、無序集合、角部序列），建輪廓、留出盤、驗證題對手方、測試題對手方的記號矩陣。

  own_long  自己前 7 到 16 手的精確前綴（雜湊）。習慣性重複整段開局的玩家，長前綴吻合幾乎等於同一人。
  seq_long  雙方前 9 到 24 手的精確前綴（雜湊）。
  own_set   自己前 3 到 10 手的「無序集合」（排序後雜湊）：同一組落點、手順不同也算吻合。
  corner    每個角（以 10 × 10 角區、換位對稱取最小）內依序出現的前 2 到 7 手（含自己或對手標記）。
            各角與對稱等價，所以捕捉「角部定式習慣」，不受跨角手順影響。
輸出 data/fam/：P_<族>.npz（輪廓，與舊 prof 同序）、G_H_<族>.npz（留出盤）、G_VOPP_<族>.npz、G_TOPP_<族>.npz、ntot_<集合>.npz。
詞彙表 = 訓練 HD 0、1 盤的本人方記號；查詢中不在詞彙表的記號丟掉但記入 ntot（與 T1 相同）。
用法：python -u build_newfam.py [族 ...]"""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
OLD = PROJECT / "experiments" / "train_overlap_2026-11-17"
OPP = PROJECT / "experiments" / "next_ideas_2026-11-21" / "opp_match"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(OLD))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import pandas as pd
from scipy import sparse

import build_profiles as bp
from src.config import CACHE_DIR, TEST_DIR
from src.data import read_questions
from src.go import parse_sgf

OUTD = HERE / "data" / "fam"
OUTD.mkdir(parents=True, exist_ok=True)
T0 = time.time()
NEWFAMS = ["own_long", "seq_long", "own_set", "corner"]
PASS = 361


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def new_tokens(M, C, tc, fam):
    n = len(M)
    rows = np.arange(n)
    if fam == "own_long":
        OM, _ = bp.own_moves(M, C, tc, 16)
        cs, oks = bp.hash_codes(OM, 7, 16)
    elif fam == "seq_long":
        cs, oks = bp.hash_codes(M[:, :24].astype(np.int64), 9, 24)
    elif fam == "own_set":
        OM, _ = bp.own_moves(M, C, tc, 10)
        cs, oks = [], []
        rng = np.random.default_rng(777).integers(1, 2 ** 62, size=10, dtype=np.int64).astype(np.uint64)
        for k in range(3, 11):
            S = np.sort(np.where(OM[:, :k] >= 0, OM[:, :k], 10_000), axis=1)  # 缺的排到最後
            with np.errstate(over="ignore"):
                h = ((S.astype(np.int64) + 2).astype(np.uint64) * rng[None, :k]).sum(1) ^ np.uint64(k * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
            cs.append(h.view(np.int64))
            oks.append(OM[:, k - 1] >= 0)
    elif fam == "corner":
        L = 60
        m = M[:, :L].astype(np.int64)
        valid = (m >= 0) & (m != PASS)
        mm = np.where(valid, m, 0)
        r, c = mm // 19, mm % 19
        q = (r >= 10) * 2 + (c >= 10)
        a = np.where(r < 10, r, 18 - r)
        b = np.where(c < 10, c, 18 - c)
        side = (C[:, :L] == tc[:, None]).astype(np.int64)
        e1 = side * 100 + a * 10 + b
        e2 = side * 100 + b * 10 + a
        R_, C_ = [], []
        for qq in range(4):
            msk = valid & (q == qq)
            order = np.argsort(~msk, axis=1, kind="stable")[:, :7]
            cnt = msk.sum(1)
            s1 = np.take_along_axis(e1, order, 1)
            s2 = np.take_along_axis(e2, order, 1)
            c1 = np.zeros(n, np.int64)
            c2 = np.zeros(n, np.int64)
            for k in range(1, 8):
                c1 = c1 * 200 + s1[:, k - 1]
                c2 = c2 * 200 + s2[:, k - 1]
                if k >= 2:
                    ok = cnt >= k
                    R_.append(rows[ok])
                    C_.append(np.minimum(c1, c2)[ok] * 8 + k)
        return np.concatenate(R_), np.concatenate(C_).astype(np.int64)
    R_ = np.concatenate([rows[o] for o in oks])
    C_ = np.concatenate([c[o] for c, o in zip(cs, oks)])
    return R_, C_


def chunked(M, C, tc, fam, step=100_000):
    rows, codes = [], []
    for s in range(0, len(M), step):
        e = min(len(M), s + step)
        r_, c_ = new_tokens(M[s:e], C[s:e], tc[s:e], fam)
        rows.append((r_ + s).astype(np.int32))
        codes.append(c_)
    return np.concatenate(rows), np.concatenate(codes)


def to_csr(rows, codes, n_rows, u):
    Vn = len(u)
    j = np.searchsorted(u, codes)
    jc = np.minimum(j, Vn - 1)
    ok = u[jc] == codes
    G = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32), (rows[ok].astype(np.int32), jc[ok].astype(np.int32))), shape=(n_rows, Vn))
    G.sum_duplicates()
    return G, np.bincount(rows, minlength=n_rows).astype(np.float32)


def main():
    fams = sys.argv[1:] or NEWFAMS
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["player_id", "rank_id", "color", "n_moves"]]
    hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
    M, C, lens, last = bp.extract_train()
    tc = meta.color.values.astype(np.int8)
    ok_tr = hd <= 1
    tabs = pd.read_pickle(OLD / "data" / "tables.pkl")
    prof = tabs["prof"]
    key = meta.player_id.values + "|" + meta.color.astype(str).values
    keys, prow = np.unique(key, return_inverse=True)
    assert (keys == prof.key.values).all()
    g_tr = np.flatnonzero(ok_tr)
    A_p = sparse.csr_matrix((np.ones(len(g_tr), np.float32), (prow[g_tr], g_tr)), shape=(len(keys), len(meta)))
    H = pd.read_pickle(HERE / "data" / "hold.pkl")["H"]
    ms = pd.read_pickle(OPP / "data" / "meta_sets.pkl")
    vg_gid, tct = ms["vg_gid"], ms["tct"]
    # 測試題
    _, tg = read_questions([bp.TEST_DIR / "rank_prediction_test_public.csv", bp.TEST_DIR / "rank_prediction_test_private.csv"])
    nt = len(tg)
    MT = np.full((nt, bp.L), -1, np.int16)
    CT = np.full((nt, bp.L), -1, np.int8)
    for i, s in enumerate(tg.sgf.values):
        m, c, _ = parse_sgf(s)
        k = min(bp.L, len(m))
        MT[i, :k], CT[i, :k] = m[:k], c[:k]
    assert (tg.color.values.astype(np.int8) == tct).all()
    log(f"訓練 {M.shape}、測試 {nt}、驗證題對手方 {len(vg_gid):,} 盤、留出盤 {len(H):,}")
    sets = {"H": (M[H.gid.values], C[H.gid.values], tc[H.gid.values]),
            "VOPP": (M[vg_gid], C[vg_gid], (1 - tc[vg_gid]).astype(np.int8)),
            "TOPP": (MT, CT, (1 - tct).astype(np.int8))}
    for fam in fams:
        rows, codes = chunked(M[g_tr], C[g_tr], tc[g_tr], fam)
        rows = g_tr[rows]
        u = np.unique(codes)
        G_all, _ = to_csr(rows, codes, len(meta), u)
        sparse.save_npz(OUTD / f"P_{fam}.npz", sparse.csr_matrix(A_p @ G_all))
        np.save(OUTD / f"vocab_{fam}.npy", u)
        log(f"{fam}：訓練記號 {len(codes):,}、詞彙 {len(u):,}、每盤 {len(codes) / len(g_tr):.1f}")
        del rows, codes, G_all
        for nm, (m_, c_, t_) in sets.items():
            r_, cd_ = chunked(m_, c_, t_, fam)
            G, ntot = to_csr(r_, cd_, len(m_), u)
            sparse.save_npz(OUTD / f"G_{nm}_{fam}.npz", G)
            np.save(OUTD / f"ntot_{nm}_{fam}.npy", ntot)
            log(f"  {nm}：{len(m_):,} 盤、每盤 {len(cd_) / len(m_):.1f} 記號、在詞彙表內 {G.sum() / max(len(cd_), 1):.3f}")
    log("完成")


if __name__ == "__main__":
    main()
