#!/usr/bin/env bash
# 2026-11-17：補齊逐盤統計需要的逐盤分數（筆電顯示卡，約 1.5 到 2 小時；可重跑接續，已存在的檔案跳過）。
#   1. 10 輪逐手模型 5 折的對手方：驗證題（runs/move_v2_e10_fixedval/fold{K}/val_game_logits_best_model_opp.npz）
#      與測試題（runs/game_heads/move_e10_opp/test_fold{K}.npz）
#   2. 5 輪逐手模型 v2 的測試題目標方（runs/game_heads/move_v2/test_fold{K}.npz）
#   3. 5 輪逐手模型 v2 的對手方：驗證題 5 折（已存在的跳過）與測試題（runs/game_heads/move_v2_opp/test_fold{K}.npz）
# 測試題都用與驗證題相同的 best_model.pth。進度寫在 runs/logs/more_heads.log。
set -uo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
PY=${PY:-python}
R=$GO_DATA_ROOT/runs
T=$GO_DATA_ROOT/data/tests
Q=("$T/rank_prediction_test_public.csv" "$T/rank_prediction_test_private.csv")
cd "$(dirname "$0")/../.."
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

val_opp() {  # $1 = run 名稱，$2 = 折號
  local F=$R/$1/fold$2/val_game_logits_best_model_opp.npz
  [ -f "$F" ] && { log "$1 fold$2 驗證題對手方已完成"; return 0; }
  log "$1 fold$2 驗證題對手方"
  "$PY" train_move.py logits --run-name "$1" --val-fold "$2" --blocks 10 --workers 6 --opponent || exit 1
}
test_scores() {  # $1 = run 名稱，$2 = 輸出資料夾名稱，$3 = 折號，$4 = 空或 --opponent
  local O=$R/game_heads/$2
  local F=$O/test_fold$3.npz
  mkdir -p "$O"
  [ -f "$F" ] && { log "$2 fold$3 測試題已完成"; return 0; }
  log "$2 fold$3 測試題（$1/fold$3/best_model.pth ${4:-目標方}）"
  "$PY" train_move.py test-scores --blocks 10 --workers 6 --ckpt-path "$R/$1/fold$3/best_model.pth" \
    --questions "${Q[@]}" --out "$F.tmp.npz" $4 || exit 1
  mv "$F.tmp.npz" "$F"
}

for K in 0 1 2 3 4; do val_opp move_v2_e10_fixedval $K; test_scores move_v2_e10_fixedval move_e10_opp $K --opponent; done
for K in 0 1 2 3 4; do test_scores move_v2 move_v2 $K ""; done
for K in 0 1 2 3 4; do val_opp move_v2 $K; done
for K in 0 1 2 3 4; do test_scores move_v2 move_v2_opp $K --opponent; done
log "全部完成"
