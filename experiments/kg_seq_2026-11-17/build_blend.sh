#!/usr/bin/env bash
# 2026-11-17：產生「題目層混合」候選提交檔（quad_b + LightGBM + 全連接網路，各折機率取幾何平均，再軟化 τ）。
# 流程：fit（quad_b，另存驗證題特徵）→ apply（quad_b 機率，另存測試題特徵）→ build_blend.py build → combine_submissions.py
# 用法：NAME=v13a_混合 HEADS="move_v2_e10_fixedval official_cosine move_v2 move_v2_e10_fixedval:opp move_v2:opp" \
#       HEAD_DIRS="move_e10 cosine move_v2 move_e10_opp move_v2_opp" TAU=0.5 bash experiments/kg_seq_2026-11-17/build_blend.sh
# 輸出：runs/submit/<日期>_<NAME>/submission_<NAME>.csv，並複製到 outputs/<日期>_<NAME>/。
# 另外會把純 quad_b 的結果也合併成 submission_<NAME>_quadb.csv，方便對照（v12 設定下應與已上傳的 v12 相同）。
set -euo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
PY=${PY:-python}
R=$GO_DATA_ROOT/runs
T=$GO_DATA_ROOT/data/tests
KG=$R/katago
: "${NAME:?要指定 NAME}" "${HEADS:?要指定 HEADS}" "${HEAD_DIRS:?要指定 HEAD_DIRS}"
TAG=${TAG:-m01234}
L2=${L2:-0.01}
TAU=${TAU:-0.5}
DAY=${DAY:-20261117}  # 下游腳本固定讀 runs/submit/20261117_v13b_序列模型混合，重現時保持預設
cd "$(dirname "$0")/../.."
OUT=$R/submit/${DAY}_$NAME
LAYER=$KG/katago_layer_${NAME}.json
mkdir -p "$OUT"
FEATS=(); for k in 0 1 2 3 4; do FEATS+=("$KG/dense/fold${k}_val_s5_$TAG.npz"); done
read -r -a HN <<< "$HEADS"; read -r -a HD <<< "$HEAD_DIRS"
[ "${#HN[@]}" -eq "${#HD[@]}" ] || { echo "HEADS 與 HEAD_DIRS 的個數不同"; exit 1; }
TARGS=(--heads-test); for i in "${!HN[@]}"; do TARGS+=("${HN[$i]}=$R/game_heads/${HD[$i]}/test_fold{K}.npz"); done

echo "[$(date '+%H:%M')] fit（quad_b，l2 $L2）"
"$PY" katago_stack.py fit --folds 0 1 2 3 4 --features "${FEATS[@]}" --phase --rich --vote --heads "${HN[@]}" \
  --mode quad_b --l2 "$L2" --out "$LAYER" --dump-val "$OUT/val_dump.npz"
for k in 0 1 2 3 4; do cp "$R/submit/20261104/probs_f$k.npz" "$OUT/"; done
cp "$R/submit/20261104/questions.sig" "$OUT/"
echo "[$(date '+%H:%M')] apply"
"$PY" katago_stack.py apply --layer "$LAYER" --features "$KG/dense/test_s5_$TAG.npz" \
  --questions "$T/rank_prediction_test_public.csv" "$T/rank_prediction_test_private.csv" \
  --probs "$OUT"/probs_f0.npz "$OUT"/probs_f1.npz "$OUT"/probs_f2.npz "$OUT"/probs_f3.npz "$OUT"/probs_f4.npz \
  "${TARGS[@]}" --dump-test "$OUT/test_dump"
"$PY" combine_submissions.py --probs "$OUT"/probs_f0_kg.npz "$OUT"/probs_f1_kg.npz "$OUT"/probs_f2_kg.npz \
  "$OUT"/probs_f3_kg.npz "$OUT"/probs_f4_kg.npz --out "$OUT/submission_${NAME}_quadb.csv" --expect 800 --tau "$TAU"
echo "[$(date '+%H:%M')] 混合"
"$PY" experiments/kg_seq_2026-11-17/build_blend.py build --val "$OUT/val_dump.npz" --test-dir "$OUT/test_dump" \
  --quadb-dir "$OUT" --out-dir "$OUT"
"$PY" combine_submissions.py --probs "$OUT"/probs_f0_blend.npz "$OUT"/probs_f1_blend.npz "$OUT"/probs_f2_blend.npz \
  "$OUT"/probs_f3_blend.npz "$OUT"/probs_f4_blend.npz --out "$OUT/submission_$NAME.csv" --expect 800 --tau "$TAU"
D=outputs/$(date +%Y-%m-%d)_$NAME
mkdir -p "$D"
cp "$OUT/submission_$NAME.csv" "$OUT/submission_${NAME}_quadb.csv" "$LAYER" "$D/"
echo "[$(date '+%H:%M')] 寫出 $D/submission_$NAME.csv"
