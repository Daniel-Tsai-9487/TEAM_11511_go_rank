#!/usr/bin/env bash
# 逐手模型 10 epochs（與筆電 fold 0 的 move_v2_e10_fixedval 相同設定），依序跑指定的 fold，每折完成後打包回傳檔。
# 用法：bash run_e10_folds.sh          （預設 fold 1 2 3 4）
#       bash run_e10_folds.sh 3 4      （只跑指定的 fold）
# 中斷後重跑同一指令：已打包的 fold 跳過，訓練中的 fold 從上一個完成的 epoch 接續。
# 執行中不要修改本檔（bash 邊執行邊讀腳本）。
set -euo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT
export PYTHONIOENCODING=utf-8
PY=${PY:-python}
RUN=move_v2_e10_fixedval
cd "$(dirname "$0")"
FOLDS=${*:-1 2 3 4}
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

for K in $FOLDS; do
  OUT=$GO_DATA_ROOT/runs/$RUN/fold$K
  ZIP=$GO_DATA_ROOT/runs/$RUN/e10_fold${K}_回傳.zip
  if [ -f "$ZIP" ]; then
    log "fold$K 已打包，跳過（$ZIP）"
    continue
  fi
  mkdir -p "$OUT"

  if [ ! -f "$OUT/val_game_logits_best_model.npz" ]; then
    log "fold$K 訓練 10 epochs（每 epoch 約 45 分，共約 7.5 小時）"
    "$PY" train_move.py train --run-name $RUN --blocks 10 --epochs 10 --val-fold $K \
      --workers 6 --pause 0 --resume 2>&1 | tee -a "$OUT/train.log"
    log "fold$K 驗證題逐盤分數（約 15 分）"
    "$PY" train_move.py logits --run-name $RUN --blocks 10 --val-fold $K --workers 6 2>&1 | tee -a "$OUT/train.log"
  fi

  log "fold$K 打包"
  "$PY" - "$OUT" "$ZIP" <<'EOF'
import sys
import zipfile
from pathlib import Path

out, zp = Path(sys.argv[1]), Path(sys.argv[2])
names = ["best_model.pth", "val_game_logits_best_model.npz", "history.csv", "config.json", "train.log"]
missing = [n for n in names if not (out / n).exists()]
if missing:
    raise SystemExit(f"缺少檔案：{missing}")
tmp = zp.with_name(zp.name + ".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(out / n, f"{out.name}/{n}")
tmp.replace(zp)
print(f"打包完成：{zp}（{zp.stat().st_size:,} 位元組）")
EOF
done
log "全部完成"
