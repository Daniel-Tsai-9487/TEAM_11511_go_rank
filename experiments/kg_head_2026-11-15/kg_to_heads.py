"""把 KataGo 主幹輸出層的結果（server_katago_ft/kg_train_head.py 的 --out 資料夾）轉成題目層逐盤統計讀的格式。

輸入：<head 資料夾>/val_fold{K}.npz（keys = gid、tgt、opp、n_tgt、n_opp）、test_fold{K}.npz（keys = 「題號_盤號」）
輸出（--name 例如 kg_s4）：
  <GO_DATA_ROOT>/runs/<name>/fold{K}/val_game_logits_best_model.npz       gids、logits（= tgt）、n_moves
  <GO_DATA_ROOT>/runs/<name>/fold{K}/val_game_logits_best_model_opp.npz   gids、logits（= opp）、n_moves
  <GO_DATA_ROOT>/runs/game_heads/<name>/test_fold{K}.npz 與 <name>_opp/test_fold{K}.npz
      question_id、game_index、logits、qids、num_games（train_move.py test-scores 的格式）
之後 katago_stack.py fit --heads <name> <name>:opp，apply --heads-test "<name>=…/game_heads/<name>/test_fold{K}.npz" …
已存在的輸出不覆蓋。

用法：python experiments/kg_head_2026-11-15/kg_to_heads.py --head-dir <GO_DATA_ROOT>/runs/kg_head_s4/head --name kg_s4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import RUNS_DIR


def save_new(path, **arrays):
    path = Path(path)
    if path.exists():
        print(f"已存在，不覆蓋：{path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"寫出 {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    for k in args.folds:
        v = np.load(Path(args.head_dir) / f"val_fold{k}.npz")
        gids = np.asarray(v["keys"]).astype(np.int64)
        for side, suffix in (("tgt", ""), ("opp", "_opp")):
            n = v["n_tgt"] if side == "tgt" else v["n_opp"]
            save_new(RUNS_DIR / args.name / f"fold{k}" / f"val_game_logits_best_model{suffix}.npz",
                     gids=gids, logits=v[side].astype(np.float32), n_moves=n.astype(np.float64))
        t = np.load(Path(args.head_dir) / f"test_fold{k}.npz")
        keys = np.asarray(t["keys"]).astype(str)
        qid = np.array([x.rsplit("_", 1)[0] for x in keys])
        gi = np.array([int(x.rsplit("_", 1)[1]) for x in keys])
        qids, first = np.unique(qid, return_index=True)
        qids = qids[np.argsort(first)]
        num = np.array([int((qid == q).sum()) for q in qids])
        for side, suffix in (("tgt", ""), ("opp", "_opp")):
            save_new(RUNS_DIR / "game_heads" / f"{args.name}{suffix}" / f"test_fold{k}.npz",
                     question_id=qid, game_index=gi, logits=t[side].astype(np.float32), qids=qids, num_games=num)


if __name__ == "__main__":
    main()
