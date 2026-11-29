# -*- coding: utf-8 -*-
"""T1 補充：測試題「本人方」逐盤記號（TTGT）。測試題本人只有約 2% 在庫，所以 TTGT 對庫的比對分數就是「不在庫」的真實對照組，
可與同一批盤的對手方（TOPP）直接比較（同一盤、同一套記號、只差哪一方）。詞彙表沿用 build_opp.py 存的 vocab_<族>.npy。
輸出 data/G_TTGT_<族>.npz、ntot_TTGT.npz。"""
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
from scipy import sparse

import build_profiles as bp
from src.data import read_questions
from src.go import parse_sgf

DATA = HERE / "data"
T0 = time.time()
L = bp.L


def main():
    test, tg = read_questions([bp.TEST_DIR / "rank_prediction_test_public.csv", bp.TEST_DIR / "rank_prediction_test_private.csv"])
    nt = len(tg)
    MT = np.full((nt, L), -1, np.int16)
    CT = np.full((nt, L), -1, np.int8)
    for i, s in enumerate(tg.sgf.values):
        m, c, _ = parse_sgf(s)
        k = min(L, len(m))
        MT[i, :k], CT[i, :k] = m[:k], c[:k]
    tct = tg.color.values.astype(np.int8)
    ntot = {}
    for fam in bp.FAMILIES:
        u = np.load(DATA / f"vocab_{fam}.npy")
        rows, codes = bp.tokens(MT, CT, tct, fam)
        ntot[fam] = np.bincount(rows, minlength=nt).astype(np.float32)
        j = np.minimum(np.searchsorted(u, codes), len(u) - 1)
        ok = u[j] == codes
        G = sparse.csr_matrix((np.ones(int(ok.sum()), np.float32), (rows[ok].astype(np.int32), j[ok].astype(np.int32))), shape=(nt, len(u)))
        G.sum_duplicates()
        sparse.save_npz(DATA / f"G_TTGT_{fam}.npz", G)
        print(f"[{time.time() - T0:5.0f}s] {fam}：在詞彙表內 {ok.mean():.3f}", flush=True)
    np.savez(DATA / "ntot_TTGT.npz", **ntot)


if __name__ == "__main__":
    main()
