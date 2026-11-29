# -*- coding: utf-8 -*-
"""由官方測試題 CSV 解析出測試題的棋步與目標方執色，供同資料夾的 prepare_data.py 使用。

競賽期間這個檔案是由另一個（未進最終版的）實驗的資料準備腳本順帶產生；程式碼包改用本檔，輸出格式相同。
輸入：<GO_DATA_ROOT>/data/tests/rank_prediction_test_{public,private}.csv
輸出：<GO_DATA_ROOT>/server_bundles/id_model/test_games.npz
      question_id、game_index、color（0 黑 1 白）、moves、colors、offsets
用法：python experiments/next_ideas_2026-11-21/id_model/make_test_games.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.config import DATA_ROOT, TEST_DIR  # noqa: E402
from src.go import parse_sgf  # noqa: E402

paths = [TEST_DIR / "rank_prediction_test_public.csv", TEST_DIR / "rank_prediction_test_private.csv"]
test = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths], ignore_index=True)
assert test.question_id.is_unique, "題目檔中有重複的 question_id"

qid, gix, tcol, mv_l, co_l, offs = [], [], [], [], [], [0]
for _, r in test.iterrows():
    for j in range(1, int(r["num_games"]) + 1):
        c = r[f"color_{j}"].strip().upper()
        sgf = r[f"sgf_{j}"]
        assert c in ("B", "W") and sgf.strip(), f"{r['question_id']} 第 {j} 盤資料不完整"
        moves, colors, _ = parse_sgf(sgf)
        qid.append(r["question_id"])
        gix.append(j)
        tcol.append(0 if c == "B" else 1)
        mv_l.append(moves)
        co_l.append(colors)
        offs.append(offs[-1] + len(moves))

out = DATA_ROOT / "server_bundles" / "id_model"
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "test_games.npz", question_id=np.array(qid), game_index=np.array(gix), color=np.array(tcol, dtype=np.int8),
         moves=np.concatenate(mv_l), colors=np.concatenate(co_l), offsets=np.asarray(offs, np.int64))
print(f"測試題 {len(set(qid))} 題、{len(qid):,} 盤、{offs[-1]:,} 手 -> {out / 'test_games.npz'}")
