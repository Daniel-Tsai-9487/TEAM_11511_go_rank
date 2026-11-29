# -*- coding: utf-8 -*-
"""CNN 逐盤分數（runs/game_heads）→ 每盤 50 維輸入：[cosine 目標, 10 輪逐手 目標, 5 輪逐手 目標, 10 輪逐手 對手, 5 輪逐手 對手]。

驗證題第 K 折用第 K 折模型的分數（OOF，與題目層 heads 的配對方式相同）；測試題第 K 折 bag 配第 K 折模型的測試分數。
每個 10 維先扣掉 10 級平均（logits 置中），再用驗證題全部盤的平均與標準差標準化（不用標籤）。
對調版（給 bag 的對手方輸出用）：目標與對手互換；測試題沒有 cosine 的對手方分數，所以對調版的 cosine 一律填 0。
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.config import RUNS_DIR  # noqa: E402

GH = RUNS_DIR / "game_heads"
SRC = ["cosine", "move_e10", "move_v2"]
_STATS = None


def _c(a):
    a = np.asarray(a, np.float64)
    return a - a.mean(1, keepdims=True)


RUNS = RUNS_DIR
VAL_RUN = {"cosine": "official_cosine", "move_e10": "move_v2_e10_fixedval", "move_v2": "move_v2"}  # 與題目層 heads 讀的驗證檔相同


def _val_file(run, k, gids, opp=False):
    z = np.load(RUNS / run / f"fold{k}" / f"val_game_logits_best_model{'_opp' if opp else ''}.npz")
    row = {int(g): i for i, g in enumerate(z["gids"])}
    miss = [int(g) for g in gids if int(g) not in row]
    assert not miss, f"{run}{' opp' if opp else ''} fold {k} 缺 {len(miss)} 盤"
    return _c(z["logits"][[row[int(g)] for g in gids]])


def _raw_val(k, gids):
    ct, et, vt = (_val_file(VAL_RUN[s], k, gids) for s in SRC)
    eo, vo = _val_file(VAL_RUN["move_e10"], k, gids, True), _val_file(VAL_RUN["move_v2"], k, gids, True)
    t = np.concatenate([ct, et, vt, eo, vo], 1)
    sw = np.concatenate([np.zeros_like(ct), eo, vo, et, vt], 1)
    return t, sw


def _stats():
    global _STATS
    if _STATS is None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        allv = []
        for k in range(5):
            z = np.load(GH / "cosine" / f"val_fold{k}.npz")
            allv.append(_raw_val(k, z["keys"])[0])
        A = np.concatenate(allv)
        _STATS = (A.mean(0), A.std(0) + 1e-6)
    return _STATS


def _norm(a, cos_zero=False):
    mu, sd = _stats()
    x = (a - mu) / sd
    if cos_zero:
        x[:, :10] = 0.0
    return torch.from_numpy(x.astype(np.float32))


def val_heads(k, gids):
    t, sw = _raw_val(k, gids)
    return _norm(t), _norm(sw, cos_zero=True)


def _test_one(name, k, keys):
    z = np.load(GH / name / f"test_fold{k}.npz")
    row = {f"{q}_{int(g)}": i for i, (q, g) in enumerate(zip(z["question_id"].astype(str), z["game_index"]))}
    miss = [x for x in keys if x not in row]
    assert not miss, f"{name} test fold {k} 缺 {len(miss)} 盤（例如 {miss[:3]}）"
    return _c(z["logits"][[row[x] for x in keys]])


def test_heads(k, keys):
    keys = [str(x) for x in keys]
    ct, et, vt = (_test_one(s, k, keys) for s in SRC)
    eo, vo = _test_one("move_e10_opp", k, keys), _test_one("move_v2_opp", k, keys)
    t = np.concatenate([ct, et, vt, eo, vo], 1)
    sw = np.concatenate([np.zeros_like(ct), eo, vo, et, vt], 1)
    return _norm(t), _norm(sw, cos_zero=True)
