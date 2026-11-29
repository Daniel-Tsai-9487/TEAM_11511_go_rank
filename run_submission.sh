#!/usr/bin/env bash
# 測試集一鍵提交：對每個已完成的 fold（有組合校準檔），跑 cosine 逐盤分數與「也看對手的 Transformer 聚合」題目分數，
# 依該 fold 的組合校準檔得到每題機率（w = 0.5），各 fold 機率平均後以期望分數決策。
#
# 用法：
#   bash run_submission.sh                       # 預設題目檔：data\tests 的 public 與 private，輸出名稱為今天日期
#   bash run_submission.sh <輸出名稱> <題目檔 ...>
# 環境變數：
#   FOLDS="0 1 2"   指定使用的 fold（預設：所有已有 combo_calib_tf_opp_w50.json 的 fold）
#   EXPECT=800      檢查總題數（預設 0 不檢查；正式提交請設 800）
#   ANSWERS=<答案檔> 有答案時（模擬題）順便計分，且不覆蓋本資料夾的 submission_rank.csv
#   KATAGO_LAYER=<katago_stack.py fit 的 json>  加上 KataGo 人類棋風特徵（各 fold 的校準後機率再套一層）
#   KATAGO_FEATURES=<npz>  測試題 KataGo 特徵（例如另一台電腦先算好的）；未給時在本機抽取，1 萬盤約 2 小時
# 輸出：<GO_DATA_ROOT>/runs/submit/<輸出名稱>/submission_rank.csv，並複製到本資料夾的 submission_rank.csv。
# 中斷後重跑同一指令會跳過已完成的步驟；題目檔內容改變時會拒絕沿用舊的中間結果。
set -euo pipefail
# 資料與模型根目錄由環境變數 GO_DATA_ROOT 指定；Python 可用 PY 指定
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
PY=${PY:-python}
R=$GO_DATA_ROOT/runs
T=$GO_DATA_ROOT/data/tests
cd "$(dirname "$0")"
TAG=${1:-$(date +%Y%m%d)}
[ $# -gt 0 ] && shift
if [ $# -gt 0 ]; then Q=("$@"); else Q=("$T/rank_prediction_test_public.csv" "$T/rank_prediction_test_private.csv"); fi
EXPECT=${EXPECT:-0}
OUT=$R/submit/$TAG
T0=$(date +%s)
log() { echo "[$(date '+%m/%d %H:%M:%S')] $*"; }

for f in "${Q[@]}"; do [ -f "$f" ] || { echo "找不到題目檔：$f"; exit 1; }; done
mkdir -p "$OUT"
SIG=$(for f in "${Q[@]}"; do echo "$(basename "$f") $(md5sum < "$f" | cut -c1-32)"; done)
if [ -f "$OUT/questions.sig" ] && [ "$(cat "$OUT/questions.sig")" != "$SIG" ]; then
  echo "$OUT 的中間結果來自不同的題目檔，請換一個輸出名稱"; exit 1
fi
echo "$SIG" > "$OUT/questions.sig"

if [ -z "${FOLDS:-}" ]; then
  FOLDS=$(for k in 0 1 2 3 4; do if [ -f "$R/agg/fold$k/combo_calib_tf_opp_w50.json" ]; then printf '%s ' "$k"; fi; done)
fi
[ -n "${FOLDS// /}" ] || { echo "沒有可用的 fold（缺少組合校準檔）"; exit 1; }
log "題目檔：${Q[*]}；使用 fold：$FOLDS；輸出：$OUT"

PROBS=()
for K in $FOLDS; do
  CALIB=$R/agg/fold$K/combo_calib_tf_opp_w50.json
  for f in "$CALIB" "$R/official_cosine/fold$K/best_model.pth" "$R/move_v2/fold$K/best_model.pth" \
           "$R/agg/fold$K/agg_tf_opp_best.pth"; do
    [ -f "$f" ] || { echo "fold$K 缺少 $f"; exit 1; }
  done
  if [ ! -f "$OUT/test_cos_f$K.npz" ]; then
    log "fold$K cosine 逐盤分數"
    "$PY" train_rank.py test-scores --features official --workers 6 \
      --ckpt-path "$R/official_cosine/fold$K/best_model.pth" --questions "${Q[@]}" --out "$OUT/test_cos_f$K.npz"
  fi
  if [ ! -f "$OUT/test_agg_f$K.npz" ]; then
    log "fold$K 聚合模型題目分數（抽目標與對手的逐手 embedding）"
    mkdir -p "$OUT/work_f$K"
    "$PY" aggregator.py test-logits --val-fold $K --arch tf --opp --blocks 10 --workers 6 \
      --ckpt-path "$R/move_v2/fold$K/best_model.pth" --questions "${Q[@]}" \
      --out "$OUT/test_agg_f$K.npz" --work-prefix "$OUT/work_f$K/test"
    rm -rf "$OUT/work_f$K"  # 中間 embedding 只在本步驟使用
  fi
  log "fold$K 校準後機率"
  "$PY" make_submission.py --scores "$OUT/test_cos_f$K.npz" --question-scores "$OUT/test_agg_f$K.npz" \
    --question-weight 0.5 --calib "$CALIB" --out "$OUT/sub_f$K.csv" --expect "$EXPECT" --save-probs "$OUT/probs_f$K.npz"
  PROBS+=("$OUT/probs_f$K.npz")
done

if [ -n "${KATAGO_LAYER:-}" ]; then
  [ -f "$KATAGO_LAYER" ] || { echo "找不到 KataGo 參數檔：$KATAGO_LAYER"; exit 1; }
  KF=${KATAGO_FEATURES:-$OUT/test_katago.npz}
  if [ ! -f "$KF" ]; then
    log "KataGo 測試題特徵（1 萬盤約 2 小時，中斷後重跑會接續）"
    # 抽樣方式與棋力設定沿用參數檔，否則 apply 會拒絕
    read -r KSTRIDE KOFFSET KPROFILES < <("$PY" -c "import json,sys; l=json.load(open(sys.argv[1],encoding='utf-8')); print(l['stride'], l['offset'], ' '.join(l['profiles']))" "$KATAGO_LAYER")
    KPROFILES=${KPROFILES//$'\r'/}  # Windows 的 Python 輸出行尾是 \r\n，read 只去掉 \n
    # shellcheck disable=SC2086  # KPROFILES 是以空白分隔的多個設定
    "$PY" katago_features.py sgf --questions "${Q[@]}" --out "$KF" --stride "$KSTRIDE" --offset "$KOFFSET" --profiles $KPROFILES
  fi
  log "套用 KataGo 層：$KATAGO_LAYER"
  "$PY" katago_stack.py apply --layer "$KATAGO_LAYER" --features "$KF" --questions "${Q[@]}" --probs "${PROBS[@]}"
  PROBS=("${PROBS[@]/%.npz/_kg.npz}")
fi

log "合併 ${#PROBS[@]} 組模型"
"$PY" combine_submissions.py --probs "${PROBS[@]}" --out "$OUT/submission_rank.csv" --expect "$EXPECT"
if [ -n "${ANSWERS:-}" ]; then  # 模擬題：只計分，不覆蓋本資料夾的上傳檔
  "$PY" score_submission.py --sub "$OUT/submission_rank.csv" --answers "$ANSWERS"
  log "完成，共 $(( ($(date +%s) - T0) / 60 )) 分鐘；結果：$OUT/submission_rank.csv"
else
  cp "$OUT/submission_rank.csv" submission_rank.csv
  log "完成，共 $(( ($(date +%s) - T0) / 60 )) 分鐘；上傳檔：$(pwd)/submission_rank.csv"
fi
