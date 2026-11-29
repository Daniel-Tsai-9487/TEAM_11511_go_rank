#!/usr/bin/env bash
# KataGo 人類棋風特徵加密抽樣：現行每 5 手取一個局面（offset 0）。本腳本依序補抽 offset 2、4、1、3，
# 每個 offset 先抽測試題、再抽 5 折驗證題，只用 4 個棋力設定；一個 offset 全部抽完就自動打包成一個 zip。
# 用法：bash run_katago_dense.sh            （offset 2 4 1 3 依序）
#       bash run_katago_dense.sh 2          （只抽指定的 offset）
#       FOLDS="2 3 4" bash run_katago_dense.sh 2   （只抽指定的 fold）
#       SKIP_TEST=1 FOLDS="2 3 4" bash run_katago_dense.sh 2   （不抽測試題，只抽指定的 fold）
# 中斷後重跑同一指令：已打包的 offset 跳過，抽到一半的檔案每 500 盤有暫存，會接續。
# 執行中不要修改本檔；不要和訓練同時跑（兩者都用顯卡）。
set -euo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT
export PYTHONIOENCODING=utf-8
PY=${PY:-python}
cd "$(dirname "$0")"
OUT=$GO_DATA_ROOT/runs/katago/dense
TESTS=$GO_DATA_ROOT/data/tests
PROFILES="rank_10k rank_2k rank_3d rank_7d"
OFFSETS=${*:-2 4 1 3}
FOLDS=${FOLDS:-2 3 4 0 1}
mkdir -p "$OUT"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

for O in $OFFSETS; do
  ZIP=$OUT/katago_dense_o${O}_回傳.zip
  if [ -f "$ZIP" ]; then
    log "offset $O 已打包，跳過（$ZIP）"
    continue
  fi

  T=$OUT/test_s5_o${O}_p4.npz
  if [ -f "$T" ]; then
    log "offset $O 測試題已完成"
  elif [ -n "${SKIP_TEST:-}" ]; then
    log "offset $O：SKIP_TEST 已設定，不抽測試題（由另一台電腦抽）"
  elif [ -f "$TESTS/rank_prediction_test_public.csv" ] && [ -f "$TESTS/rank_prediction_test_private.csv" ]; then
    log "offset $O 測試題（約 180 萬次評估）"
    "$PY" katago_features.py sgf --questions "$TESTS/rank_prediction_test_public.csv" "$TESTS/rank_prediction_test_private.csv" \
      --offset $O --profiles $PROFILES --out "$T"
  else
    log "offset $O：找不到 $TESTS 底下的兩個測試題 CSV，略過測試題（請改由另一台電腦抽取）"
  fi

  for K in $FOLDS; do
    F=$OUT/fold${K}_val_s5_o${O}_p4.npz
    if [ -f "$F" ]; then
      log "offset $O fold$K 已完成"
      continue
    fi
    log "offset $O fold$K（約 410 萬次評估）"
    "$PY" katago_features.py val --val-fold $K --offset $O --profiles $PROFILES --out "$F"
  done

  log "offset $O 打包"
  "$PY" - "$OUT" "$ZIP" "$O" $FOLDS <<'EOF'
import sys
import zipfile
from pathlib import Path

out, zp, o, folds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
names = [f"fold{k}_val_s5_o{o}_p4.npz" for k in folds]
missing = [n for n in names if not (out / n).exists()]
if missing:
    raise SystemExit(f"缺少檔案：{missing}")
test = f"test_s5_o{o}_p4.npz"
if (out / test).exists():
    names.insert(0, test)
tmp = zp.with_name(zp.name + ".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(out / n, n)
tmp.replace(zp)
print(f"打包完成：{zp}（{zp.stat().st_size:,} 位元組，{len(names)} 個檔）")
EOF
done
log "全部完成"
