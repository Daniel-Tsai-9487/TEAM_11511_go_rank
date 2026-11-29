#!/usr/bin/env bash
# 一個 fold 的完整流程：cosine 整盤模型 -> 逐手模型 v2 -> 抽 embedding（目標、對手）-> 也看對手的 Transformer 聚合 -> 組合校準。
# 用法：bash run_fold.sh 2
# 中斷後重跑同一指令即可：已完成的步驟依輸出檔跳過，訓練中的模型從上一個完成的 epoch 接續。
set -euo pipefail
K=${1:?請指定 fold，例如 bash run_fold.sh 2}
# 資料與模型根目錄由環境變數 GO_DATA_ROOT 指定；Python 可用 PY 指定
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
PY=${PY:-python}
R=$GO_DATA_ROOT/runs
cd "$(dirname "$0")"
log() { echo "[$(date '+%m/%d %H:%M')] fold$K $*"; }

COS=$R/official_cosine/fold$K
MOVE=$R/move_v2/fold$K
AGG=$R/agg/fold$K
mkdir -p "$COS" "$MOVE" "$AGG"

# 1. cosine 整盤模型（每 epoch 約 37 分，epoch 間休息 5 分）
if [ ! -f "$COS/val_game_logits_best_model.npz" ]; then
  log "cosine 訓練"
  "$PY" train_rank.py train --features official --run-name official_cosine --sched cosine \
    --val-fold $K --workers 6 --pause 5 --resume >> "$COS/train.log" 2>&1
  log "cosine 驗證折逐盤分數"
  "$PY" train_rank.py logits --features official --run-name official_cosine --val-fold $K --workers 6 >> "$COS/train.log" 2>&1
  "$PY" eval_questions.py --val-fold $K --logits "$COS/val_game_logits_best_model.npz" > "$COS/eval.txt" 2>&1
  sleep 300
fi

# 2. 逐手模型 v2（10 blocks，每 epoch 約 50 分，epoch 間休息 10 分）
if [ ! -f "$MOVE/val_game_logits_best_model.npz" ]; then
  log "逐手模型訓練"
  "$PY" train_move.py train --run-name move_v2 --blocks 10 --epochs 5 --pause 10 \
    --val-fold $K --workers 6 --resume >> "$MOVE/train.log" 2>&1
  log "逐手模型驗證折逐盤分數"
  "$PY" train_move.py logits --run-name move_v2 --blocks 10 --val-fold $K --workers 6 >> "$MOVE/train.log" 2>&1
  "$PY" eval_questions.py --val-fold $K --logits "$MOVE/val_game_logits_best_model.npz" > "$MOVE/eval.txt" 2>&1
  sleep 300
fi

# 3. 抽目標玩家與對手的逐手 embedding（各約 1 到 1.5 小時、各約 11 到 13 GB）
CKPT=$MOVE/best_model.pth
if [ ! -f "$AGG/val_meta.npz" ]; then
  log "抽目標玩家 embedding"
  "$PY" aggregator.py extract --val-fold $K --ckpt-path "$CKPT" --blocks 10 --workers 6 >> "$AGG/log.txt" 2>&1
  sleep 300
fi
if [ ! -f "$AGG/val_opp_meta.npz" ]; then
  log "抽對手 embedding"
  "$PY" aggregator.py extract --val-fold $K --ckpt-path "$CKPT" --blocks 10 --workers 6 --opponent >> "$AGG/log.txt" 2>&1
  sleep 300
fi

# 4. 也看對手的 Transformer 聚合（約 22 到 37 分）與組合校準
if [ ! -f "$AGG/val_question_logits_tf_opp.npz" ]; then
  log "聚合模型訓練與評估"
  "$PY" aggregator.py train --val-fold $K --arch tf --opp >> "$AGG/log_opp.txt" 2>&1
  "$PY" aggregator.py eval --val-fold $K --arch tf --opp >> "$AGG/log_opp.txt" 2>&1
fi
if [ ! -f "$AGG/combo_calib_tf_opp_w50.json" ]; then
  log "組合校準（w = 0.5）"
  "$PY" aggregator.py combo --val-fold $K --arch tf --opp \
    --games-npz "$COS/val_game_logits_best_model.npz" --w 0.5 >> "$AGG/log_opp.txt" 2>&1
fi
log "完成"
