#!/usr/bin/env bash
# 2026-11-16：替 10 輪逐手模型（move_v2_e10_fixedval）的 5 折 best_model.pth 算測試題 1 萬盤的逐盤分數。
# 用途：題目層的「逐手模型逐盤統計」特徵（katago_stack.py fit/apply --heads），驗證題用的是同一個 best_model.pth
# 的 val_game_logits_best_model.npz，所以測試題也必須用 best_model.pth（fold 2、3 是第 8 輪、fold 4 是第 5 輪，不是 epoch_10）。
# 輸出：<GO_DATA_ROOT>/runs/game_heads/move_e10/test_fold{K}.npz（train_move.py test-scores 的格式）。已存在就跳過。
# 用法：bash experiments/kg_head_2026-11-15/run_test_heads.sh [move_v2_e10_fixedval] [move_e10]
set -uo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
PY=${PY:-python}
RUN=${1:-move_v2_e10_fixedval}
NAME=${2:-move_e10}
R=$GO_DATA_ROOT/runs
T=$GO_DATA_ROOT/data/tests
OUT=$R/game_heads/$NAME
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
for K in 0 1 2 3 4; do
  F=$OUT/test_fold$K.npz
  if [ -f "$F" ]; then echo "[$(date '+%m/%d %H:%M')] fold$K 已完成"; continue; fi
  echo "[$(date '+%m/%d %H:%M')] fold$K 測試題逐盤分數（$RUN/fold$K/best_model.pth）"
  "$PY" train_move.py test-scores --blocks 10 --workers 6 --ckpt-path "$R/$RUN/fold$K/best_model.pth" \
    --questions "$T/rank_prediction_test_public.csv" "$T/rank_prediction_test_private.csv" --out "$F.tmp.npz" || exit 1
  mv "$F.tmp.npz" "$F"
done
echo "[$(date '+%m/%d %H:%M')] 全部完成：$OUT"
