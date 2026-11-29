# -*- coding: utf-8 -*-
"""第一步：訓練玩家（玩家 × 執色）的棋風輪廓、驗證題與測試題的同一套記號計數（只用 CPU、單一行程、numpy 向量化）。

每盤只看前 80 手（自己的前 40 手內），記號族與 next_directions_2026-11-17/linking/linkfeat.py 相同定義，但改成向量化：
  raw_own 自己前 1-6 手原始座標；raw_seq 雙方前 2-8 手；can_own 自己前 2-6 手（8 種對稱取最小）；
  can_seq 雙方前 3-7 手（8 種對稱取最小）；resp 前 80 手內對上一手的回應；joseki 同角的「對方一手 → 自己一手」；
  place 自己前 30 手的角落位型與二元組；rawpos 自己前 15 手的原始落點。
只用讓子數 0、1 的盤（測試題沒有 HD 2 以上的盤；驗證題中這些盤的顏色標記相反）。
輸出（本資料夾 data/）：P_<族>.npz（輪廓 × 記號計數）、QV_<族>.npz（驗證 10,000 題）、QT_<族>.npz（測試 800 題）、
  tables.pkl（輪廓表、驗證題表、測試題表，含每盤統計的平均）。
用法：python -u experiments/train_overlap_2026-11-17/build_profiles.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import CACHE_DIR, RUNS_DIR, TEST_DIR
from src.data import read_questions
from src.go import parse_sgf, sgf_handicap

OUT = HERE / "data"
OUT.mkdir(exist_ok=True)
T0 = time.time()
L = 80
PASS = 361
FAMILIES = ["raw_own", "raw_seq", "can_own", "can_seq", "resp", "joseki", "place", "rawpos"]

# 8 種對稱
_R, _C = np.arange(361) // 19, np.arange(361) % 19
SYM = []
for t in range(8):
    r, c = _R.copy(), _C.copy()
    if t & 1:
        c = 18 - c
    if t & 2:
        r = 18 - r
    if t & 4:
        r, c = c, r
    SYM.append(np.concatenate([r * 19 + c, [PASS]]))
SYM = np.stack(SYM).astype(np.int64)  # (8, 362)
P_R = np.concatenate([_R, [-99]])
P_C = np.concatenate([_C, [-99]])
LA = np.minimum(P_R, 18 - P_R)
LB = np.minimum(P_C, 18 - P_C)
LQ = (P_R > 9) * 2 + (P_C > 9)


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def extract_train():
    off = np.load(CACHE_DIR / "offsets.npy")
    mv = np.load(CACHE_DIR / "moves.npy", mmap_mode="r")
    cl = np.load(CACHE_DIR / "colors.npy", mmap_mode="r")
    n = len(off) - 1
    lens = np.diff(off)
    M = np.full((n, L), -1, np.int16)
    C = np.full((n, L), -1, np.int8)
    for s in range(0, n, 100_000):
        e = min(n, s + 100_000)
        j = np.arange(L)[None, :]
        ok = j < lens[s:e, None]
        idx = np.where(ok, off[s:e, None] + j, 0)
        M[s:e] = np.where(ok, mv[idx], -1)
        C[s:e] = np.where(ok, cl[idx], -1)
    last = np.asarray(cl[off[1:] - 1]).astype(np.int8)
    return M, C, lens, last


def own_moves(M, C, tc, k):
    isown = C == tc[:, None]
    order = np.argsort(~isown, axis=1, kind="stable")[:, :k]
    OM = np.take_along_axis(M, order, 1).astype(np.int64)
    cnt = isown.sum(1)
    valid = np.arange(k)[None, :] < cnt[:, None]
    OM[~valid] = -1
    return OM, cnt


def poly_codes(S, kmin, kmax, tag_base):
    """S：(n, kmax) 非負整數（-1 表示缺）；回傳前 k 手（k = kmin..kmax）的精確 base-362 編碼與有效遮罩。"""
    out_c, out_ok = [], []
    code = np.zeros(len(S), np.int64)
    for k in range(1, kmax + 1):
        code = code * 362 + np.maximum(S[:, k - 1], 0)
        if k >= kmin:
            out_c.append(code + k * tag_base)
            out_ok.append(S[:, k - 1] >= 0)
    return out_c, out_ok


def hash_codes(S, kmin, kmax):
    out_c, out_ok = [], []
    h = np.zeros(len(S), np.uint64)
    with np.errstate(over="ignore"):
        for k in range(1, kmax + 1):
            h = h * np.uint64(1_000_003) + (S[:, k - 1].astype(np.int64) + 2).astype(np.uint64)
            if k >= kmin:
                out_c.append((h ^ np.uint64(k * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)).view(np.int64))
                out_ok.append(S[:, k - 1] >= 0)
    return out_c, out_ok


def canon_codes(S, kmin, kmax, tag_base):
    """8 種對稱下前 k 手的字典序最小（以 base-362 編碼比較）。"""
    n = len(S)
    best = [None] * (kmax + 1)
    for t in range(8):
        St = np.where(S >= 0, SYM[t][np.maximum(S, 0)], -1)
        code = np.zeros(n, np.int64)
        for k in range(1, kmax + 1):
            code = code * 362 + np.maximum(St[:, k - 1], 0)
            if k >= kmin:
                best[k] = code.copy() if best[k] is None else np.minimum(best[k], code)
    return [best[k] + k * tag_base for k in range(kmin, kmax + 1)], [S[:, k - 1] >= 0 for k in range(kmin, kmax + 1)]


def tokens(M, C, tc, fam):
    """回傳 (列號 int64, 記號 int64)。"""
    n = len(M)
    rows = np.arange(n)
    cs, oks = [], []
    if fam in ("raw_own", "can_own", "place", "rawpos"):
        OM, cnt = own_moves(M, C, tc, 30)
    if fam == "raw_own":
        cs, oks = poly_codes(OM[:, :6], 1, 6, 362 ** 6)
    elif fam == "raw_seq":
        cs, oks = hash_codes(M[:, :8].astype(np.int64), 2, 8)
    elif fam == "can_own":
        cs, oks = canon_codes(OM[:, :6], 2, 6, 362 ** 6)
    elif fam == "can_seq":
        cs, oks = canon_codes(M[:, :7].astype(np.int64), 3, 7, 362 ** 7)
    elif fam in ("resp", "joseki"):
        p0 = M[:, :-1].astype(np.int64)
        p1 = M[:, 1:].astype(np.int64)
        i = np.arange(1, L)[None, :]
        ok = (C[:, 1:] == tc[:, None]) & (p0 >= 0) & (p0 != PASS) & (p1 >= 0) & (p1 != PASS)
        p0c, p1c = np.where(ok, p0, 0), np.where(ok, p1, 0)
        dx = np.abs(P_C[p1c] - P_C[p0c])
        dy = np.abs(P_R[p1c] - P_R[p0c])
        if fam == "resp":
            line = np.minimum(np.minimum(P_C[p1c], 18 - P_C[p1c]), np.minimum(P_R[p1c], 18 - P_R[p1c]))
            line = np.minimum(line, 5)
            ph = np.minimum(i // 20, 3)
            near = np.maximum(dx, dy) <= 4
            a = np.where(near, np.minimum(dx, dy), 9)
            b = np.where(near, np.maximum(dx, dy), 9)
            code = ((a * 10 + b) * 6 + line) * 4 + ph
        else:
            a0, b0, q0 = LA[p0c], LB[p0c], LQ[p0c]
            a1, b1, q1 = LA[p1c], LB[p1c], LQ[p1c]
            ok = ok & (q0 == q1) & (np.maximum(dx, dy) <= 5)
            sw = (a1 > b1) | ((a1 == b1) & (a0 > b0))
            a0, b0 = np.where(sw, b0, a0), np.where(sw, a0, b0)
            a1, b1 = np.where(sw, b1, a1), np.where(sw, a1, b1)
            ph = np.minimum(i // 40, 1)
            code = ((((a0 * 10 + b0) * 10 + a1) * 10 + b1) * 2 + ph)
        r = np.broadcast_to(rows[:, None], code.shape)
        return r[ok], code[ok].astype(np.int64)
    elif fam == "place":
        j = np.arange(30)[None, :]
        ok = (OM >= 0) & (OM != PASS)
        p = np.where(ok, OM, 0)
        t0 = np.minimum(np.minimum(LA[p], LB[p]), 7)
        t1 = np.minimum(np.maximum(LA[p], LB[p]), 7)
        uni = 1_000_000 + (np.minimum(j // 5, 5) * 8 + t0) * 8 + t1
        r = np.broadcast_to(rows[:, None], uni.shape)
        R1, C1 = r[ok], uni[ok]
        okb = ok[:, 1:] & ok[:, :-1] & (j[:, 1:] < 20)
        pp = p[:, :-1]
        u0, u1 = t0[:, :-1], t1[:, :-1]
        same = (LQ[pp] == LQ[p[:, 1:]]).astype(np.int64)
        bi = 2_000_000 + ((((u0 * 8 + u1) * 8 + t0[:, 1:]) * 8 + t1[:, 1:]) * 2 + same)
        rb = np.broadcast_to(rows[:, None], bi.shape)
        return np.concatenate([R1, rb[okb]]), np.concatenate([C1, bi[okb]]).astype(np.int64)
    elif fam == "rawpos":
        j = np.arange(15)[None, :]
        OM15 = OM[:, :15]
        ok = (OM15 >= 0) & (OM15 != PASS)
        code = (j // 5) * 362 + OM15
        r = np.broadcast_to(rows[:, None], code.shape)
        return r[ok], code[ok].astype(np.int64)
    R_ = np.concatenate([rows[o] for o in oks])
    C_ = np.concatenate([c[o] for c, o in zip(cs, oks)])
    return R_, C_


def main():
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["player_id", "rank_id", "color", "n_moves"]]
    hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
    M, C, lens, last = extract_train()
    tc_train = meta.color.values.astype(np.int8)
    log(f"訓練棋步前 {L} 手抽出：{M.shape}")

    # 測試題
    test, tg = read_questions([TEST_DIR / "rank_prediction_test_public.csv", TEST_DIR / "rank_prediction_test_private.csv"])
    nt = len(tg)
    MT = np.full((nt, L), -1, np.int16)
    CT = np.full((nt, L), -1, np.int8)
    lt, lastt, hdt = np.zeros(nt, np.int64), np.zeros(nt, np.int8), np.zeros(nt, np.int64)
    for i, s in enumerate(tg.sgf.values):
        m, c, _ = parse_sgf(s)
        k = min(L, len(m))
        MT[i, :k], CT[i, :k] = m[:k], c[:k]
        lt[i], lastt[i], hdt[i] = len(m), c[-1] if len(c) else -1, sgf_handicap(s)
    tct = tg.color.values.astype(np.int8)
    log(f"測試 {nt:,} 盤；HD 分布 {np.bincount(hdt).tolist()}")

    MA = np.concatenate([M, MT])
    CA = np.concatenate([C, CT])
    TCA = np.concatenate([tc_train, tct])
    del M, C, MT, CT
    NG = len(MA)
    lenA = np.concatenate([lens, lt]).astype(np.float64)
    lastA = (np.concatenate([last, lastt]) == TCA).astype(np.float64)
    hdA = np.concatenate([hd, hdt])

    # 輪廓：（玩家, 執色），只用 HD 0、1 的訓練盤
    ok_tr = hd <= 1
    key = meta.player_id.values + "|" + meta.color.astype(str).values
    keys, prow = np.unique(key, return_inverse=True)
    prof = pd.DataFrame({"key": keys})
    prof["player_id"] = prof.key.str.split("|").str[0]
    prof["color"] = prof.key.str.split("|").str[1].astype(int)
    rk = pd.Series(meta.rank_id.values).groupby(prow).first()
    prof["rank_id"] = rk.reindex(range(len(keys))).values
    g_tr = np.flatnonzero(ok_tr)
    A_p = sparse.csr_matrix((np.ones(len(g_tr)), (prow[g_tr], g_tr)), shape=(len(keys), NG))

    # 驗證題
    vq = pd.concat([pd.read_pickle(RUNS_DIR / "split" / f"val_fold{k}_questions.pkl").assign(fold=k) for k in range(5)], ignore_index=True)
    vr, vc = [], []
    for i, g in enumerate(vq.gids.values):
        g = np.asarray(g, np.int64)
        g = g[hd[g] <= 1]
        vr.append(np.full(len(g), i))
        vc.append(g)
    vr, vc = np.concatenate(vr), np.concatenate(vc)
    A_v = sparse.csr_matrix((np.ones(len(vr)), (vr, vc)), shape=(len(vq), NG))
    vq["used"] = np.asarray(A_v.sum(1)).ravel().astype(int)
    vq["pure"] = vq.used == vq.num_games
    prof_of = {k_: i for i, k_ in enumerate(keys)}
    vq["prow"] = [prof_of[f"{p}|{c}"] for p, c in zip(vq.player_id.values, vq.color.values)]
    # 測試題
    qids = test.question_id.values
    qrow = tg.question_id.map({x: i for i, x in enumerate(qids)}).values
    A_t = sparse.csr_matrix((np.ones(nt), (qrow, len(meta) + np.arange(nt))), shape=(len(test), NG))
    tq = pd.DataFrame({"question_id": qids, "num_games": test.num_games.astype(int).values})
    tq["color"] = pd.Series(tct).groupby(qrow).first().values
    tq["used"] = np.asarray(A_t.sum(1)).ravel().astype(int)

    # 每盤統計 → 輪廓、題目的平均與平方平均
    S = np.stack([lenA / 100, (lenA / 100) ** 2, lastA, (hdA == 1).astype(np.float64)], 1)
    for nm, A, T in (("prof", A_p, prof), ("val", A_v, vq), ("test", A_t, tq)):
        cnt = np.asarray(A.sum(1)).ravel()
        agg = (A @ S) / np.maximum(cnt, 1)[:, None]
        T["n"] = cnt
        T["len_mean"] = agg[:, 0]
        T["len_std"] = np.sqrt(np.maximum(agg[:, 1] - agg[:, 0] ** 2, 0))
        T["last_own"] = agg[:, 2]
        T["hd1"] = agg[:, 3]
    log(f"輪廓 {len(prof):,} 個（盤數中位數 {int(prof.n.median())}）；驗證題 {len(vq):,}（全為 HD 0、1 的 {int(vq.pure.sum()):,}）；測試題 {len(tq)}")
    pd.to_pickle({"prof": prof, "val": vq, "test": tq}, OUT / "tables.pkl")

    for fam in FAMILIES:
        rows, codes = [], []
        for s in range(0, NG, 100_000):
            e = min(NG, s + 100_000)
            r_, c_ = tokens(MA[s:e], CA[s:e], TCA[s:e], fam)
            rows.append((r_ + s).astype(np.int32))
            codes.append(c_)
        rows, codes = np.concatenate(rows), np.concatenate(codes)
        u, col = np.unique(codes, return_inverse=True)
        del codes
        G = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, col.astype(np.int32))), shape=(NG, len(u)))
        del rows, col
        G.sum_duplicates()
        for nm, A in (("P", A_p), ("QV", A_v), ("QT", A_t)):
            X = sparse.csr_matrix(A.astype(np.float32) @ G)
            sparse.save_npz(OUT / f"{nm}_{fam}.npz", X)
        log(f"{fam}：{len(u):,} 種記號、每盤平均 {G.nnz / NG:.1f} 種")
        del G
    log("完成")


if __name__ == "__main__":
    main()
