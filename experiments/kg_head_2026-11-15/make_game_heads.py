"""把現有模型的驗證題逐盤分數存成 kg_head_eval.py 讀的格式（val_fold{K}.npz：keys、tgt、opp、n_tgt、n_opp）。

現有模型：逐手模型 v2（5 epochs）、10 epochs 版、cosine 整盤模型。它們的逐盤分數原本只透過聚合模型或固定權重進到正式組合，
這裡讓題目層直接讀它們的逐盤統計。對手方分數只有少數檔案有（檔名 *_opp.npz），沒有時填 0，kg_head_eval.py 會略過對手特徵。

用法：python experiments/kg_head_2026-11-15/make_game_heads.py
輸出：<GO_DATA_ROOT>/runs/game_heads/<名稱>/val_fold{K}.npz
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import RUNS_DIR as RUNS  # noqa: E402
SOURCES = {"move_e10": "move_v2_e10_fixedval", "move_v2": "move_v2", "cosine": "official_cosine"}


def log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


for name, run in SOURCES.items():
    out = RUNS / "game_heads" / name
    out.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        d = RUNS / run / f"fold{k}"
        z = np.load(d / "val_game_logits_best_model.npz")
        n = len(z["gids"])
        tgt = log_softmax(z["logits"]).astype(np.float32)
        opp_path = d / "val_game_logits_best_model_opp.npz"
        opp = np.zeros((n, 10), np.float32)
        n_opp = np.zeros(n, np.int32)
        if opp_path.exists():
            zo = np.load(opp_path)
            assert (zo["gids"] == z["gids"]).all()
            opp, n_opp = log_softmax(zo["logits"]).astype(np.float32), np.ones(n, np.int32)
        n_tgt = z["n_moves"].astype(np.int32) if "n_moves" in z.files else np.ones(n, np.int32)
        np.savez(out / f"val_fold{k}.npz", keys=z["gids"], tgt=tgt, opp=opp, n_tgt=n_tgt, n_opp=n_opp)
        print(f"{name} fold {k}：{n:,} 盤，對手分數 {'有' if opp_path.exists() else '無'}", flush=True)
