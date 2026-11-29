"""（在筆電上執行一次）產生伺服器需要的索引檔 index.npz，讓伺服器不必帶快取與 pickle。

index.npz 的陣列都以 gid 對齊（gid = train_D、C、B、A、1D…6D 十個 CSV 依序串接後的列號，共 100 萬盤）：
  rank_id (int8)   這一盤被標記的玩家的等級 0..9
  color   (int8)   被標記的玩家執黑（0）或執白（1）
  fold    (int8)   被標記的玩家所屬的折 0..4（依玩家切分，runs/split/folds.csv）
  qgame   (bool)   這一盤是否出現在任何一折的驗證題裡（共約 11.5 萬盤）
  n_moves (int16)  手數

用法：python server_katago_ft/kg_make_index.py --out <GO_DATA_ROOT>/server_bundle/index.npz
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd

from src.config import RUNS_DIR
from src.data import load_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    meta = load_meta()
    assert (meta.gid.values == np.arange(len(meta))).all()
    folds = pd.read_csv(RUNS_DIR / "split" / "folds.csv", dtype={"player_id": str}).set_index("player_id").fold
    fold = meta.player_id.map(folds).values
    assert not np.isnan(fold.astype(float)).any(), "有玩家不在 folds.csv"
    qgame = np.zeros(len(meta), bool)
    for k in range(5):
        q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{k}_questions.pkl")
        g = np.unique(np.concatenate(q.gids.values))
        assert (fold[g] == k).all(), f"fold {k} 的驗證題含有其他折的玩家"
        assert all((meta.color.values[np.asarray(x)] == c).all() for x, c in zip(q.gids.values, q.color.values))
        qgame[g] = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, rank_id=meta.rank_id.values.astype(np.int8), color=meta.color.values.astype(np.int8),
             fold=fold.astype(np.int8), qgame=qgame, n_moves=meta.n_moves.values.astype(np.int16))
    print(f"寫出 {args.out}：{len(meta):,} 盤；驗證題用到 {int(qgame.sum()):,} 盤；各折盤數 {np.bincount(fold.astype(int)).tolist()}")


if __name__ == "__main__":
    main()
