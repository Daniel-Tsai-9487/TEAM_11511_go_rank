#!/usr/bin/env bash
# m3 第二版額外特徵（Xe 66 欄）的分塊收集：依序跑 9、0，再並行 1、2，最後 3。
# 每個分塊約 6 分鐘、約 3 GB 記憶體，輸出 <GO_DATA_ROOT>/m3_work/col2_<分塊>.npz（每個約 1.4 GB）。
set -euo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
cd "$(dirname "$0")"
export GO_DATA_ROOT PYTHONUTF8=1 PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 M3_V2=1
PY=${PY:-python}
"$PY" -u collect.py 9 > collect2_9.log 2>&1
"$PY" -u collect.py 0 > collect2_0.log 2>&1
"$PY" -u collect.py 1 > collect2_1.log 2>&1 &
P1=$!
"$PY" -u collect.py 2 > collect2_2.log 2>&1 &
P2=$!
wait "$P1"
wait "$P2"
"$PY" -u collect.py 3 > collect2_3.log 2>&1
echo "完成"
