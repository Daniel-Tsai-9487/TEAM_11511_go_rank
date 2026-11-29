#!/usr/bin/env bash
# 最終版 v18g 的完整重現流程，依相依順序分成階段。每個階段可單獨執行，方便除錯與接續。
#
# 用法（在程式包任何位置都可執行）：
#   export GO_DATA_ROOT=/path/to/go_data          # 資料、快取、模型的根目錄（見 README「資料放置」）
#   bash scripts/reproduce.sh list                # 列出階段
#   bash scripts/reproduce.sh data base           # 依序執行指定階段
#
# 說明：
# - 各階段的指令依競賽期間的腳本與執行紀錄整理；競賽時分多天、多台電腦執行，本腳本沒有整條從頭跑過。
# - 整條流程估計約 155 到 185 GPU 小時（見 README「硬體與時間」）。
# - id_train 是在另一台 GPU 伺服器上執行的手動階段。
# - 執行中請勿修改本檔（bash 邊執行邊讀腳本）。
set -euo pipefail
: "${GO_DATA_ROOT:?請先設定環境變數 GO_DATA_ROOT（資料根目錄）}"
export GO_DATA_ROOT PYTHONIOENCODING=utf-8
export PY=${PY:-python}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

R="$GO_DATA_ROOT/runs"
T="$GO_DATA_ROOT/data/tests"
TESTS=("$T/rank_prediction_test_public.csv" "$T/rank_prediction_test_private.csv")
EX="$ROOT/experiments"
BAG="$EX/kg_seq_2026-11-17"
N21="$EX/next_ideas_2026-11-21"
M3="$EX/next_ideas_2026-11-23/matcher_m3"
HD="$EX/prof_2026-11-21/hd_v14b"
SUB="$R/submit"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
run_in() { local d=$1; shift; (cd "$d" && "$@"); }

STAGES="data base e10 test_base heads hd_index katago kgseq v13b bag match_t1 match2 m3 v17_oof m3_feat id_data id_train id_feat hd experts opp_bag final"

stage_data() {  # 解析訓練資料、依玩家切 5 折與模擬驗證題
  "$PY" prepare_data.py
  "$PY" make_split.py
}

stage_base() {  # 每折：整盤 cosine ResNet、逐手模型 v2、聚合 Transformer、組合校準（每折約 11 到 12 小時）
  for k in 0 1 2 3 4; do PY="$PY" bash run_fold.sh $k; done
}

stage_e10() {  # 逐手模型 10 epochs（題目層逐盤統計用；每折約 7 到 8 小時）
  PY="$PY" bash run_e10_folds.sh 0 1 2 3 4
}

stage_test_base() {  # 測試題基礎機率 C；輸出名稱固定為 20261104（下游腳本讀這個資料夾）
  FOLDS="0 1 2 3 4" EXPECT=800 PY="$PY" bash run_submission.sh 20261104
}

stage_heads() {  # 逐盤分數：測試題與驗證題對手方，整理成 game_heads
  PY="$PY" bash experiments/kg_head_2026-11-15/run_test_heads.sh move_v2_e10_fixedval move_e10
  PY="$PY" bash experiments/kg_head_2026-11-15/run_more_heads.sh
  mkdir -p "$R/game_heads/cosine"
  for k in 0 1 2 3 4; do cp "$SUB/20261104/test_cos_f$k.npz" "$R/game_heads/cosine/test_fold$k.npz"; done
  "$PY" experiments/kg_head_2026-11-15/make_game_heads.py
}

stage_hd_index() {  # 讓子查表（需 data/v1.1/training，且要在 heads 之後）與序列模型索引
  "$PY" experiments/hd_v11_2026-11-02/hd_census.py
  mkdir -p "$GO_DATA_ROOT/server_bundle"
  "$PY" server_katago_ft/kg_make_index.py --out "$GO_DATA_ROOT/server_bundle/index.npz"
}

stage_katago() {  # KataGo 人類棋風特徵：offset 0（8 設定）加 offset 1 到 4（4 設定），再合併（OpenCL 需數天）
  for k in 0 1 2 3 4; do "$PY" katago_features.py val --val-fold $k; done
  "$PY" katago_features.py sgf --questions "${TESTS[@]}" --out "$SUB/test_katago.npz"
  FOLDS="0 1 2 3 4" PY="$PY" bash run_katago_dense.sh 2 4 1 3
  local D="$R/katago/dense"
  for k in 0 1 2 3 4; do
    "$PY" katago_merge.py --base "$R/katago/fold${k}_val_s5.npz" \
      --extra "$D/fold${k}_val_s5_o1_p4.npz" "$D/fold${k}_val_s5_o2_p4.npz" "$D/fold${k}_val_s5_o3_p4.npz" "$D/fold${k}_val_s5_o4_p4.npz" \
      --out "$D/fold${k}_val_s5_m01234.npz"
  done
  "$PY" katago_merge.py --base "$SUB/test_katago.npz" \
    --extra "$D/test_s5_o1_p4.npz" "$D/test_s5_o2_p4.npz" "$D/test_s5_o3_p4.npz" "$D/test_s5_o4_p4.npz" \
    --out "$D/test_s5_m01234.npz"
}

stage_kgseq() {  # KataGo 逐盤序列模型，輸出轉成題目層來源 kgseq、kgseq:opp
  "$PY" "$BAG/kg_seq.py" final --epochs 10 --out "$R/kg_seq/head_d64"
  "$PY" experiments/kg_head_2026-11-15/kg_to_heads.py --head-dir "$R/kg_seq/head_d64" --name kgseq
}

stage_v13b() {  # 題目層特徵（222 維）與 quad_b、LightGBM、MLP 三成員混合；寫出 val_dump 與 test_dump
  NAME=v13b_序列模型混合 TAU=0.5 PY="$PY" \
  HEADS="move_v2_e10_fixedval official_cosine move_v2 move_v2_e10_fixedval:opp move_v2:opp kgseq kgseq:opp" \
  HEAD_DIRS="move_e10 cosine move_v2 move_e10_opp move_v2_opp kgseq kgseq_opp" \
  bash "$BAG/build_blend.sh"
}

stage_bag() {  # 題目層序列模型 bag5 的 5 個成員（每組約 30 分）與三種子平均 ens3
  local B="$R/kg_bag"
  "$PY" "$BAG/kg_bag.py" final --epochs 8 --out "$B/d64_e8"
  "$PY" "$BAG/kg_bag.py" final --epochs 8 --seed 100 --out "$B/d64_e8_s100"
  "$PY" "$BAG/kg_bag.py" final --epochs 8 --seed 200 --out "$B/d64_e8_s200"
  "$PY" "$BAG/kg_bag.py" final --epochs 8 --mix 0.25 --out "$B/mix_0.25"
  "$PY" "$EX/next_ideas_2026-11-20/bag_heads/kg_bag_heads.py" final --epochs 8 --out "$B/heads_5f"
  "$PY" "$BAG/merge_bag_seeds.py" --dirs "$B/d64_e8" "$B/d64_e8_s100" "$B/d64_e8_s200" --out "$B/d64_e8_ens3"
}

stage_match_t1() {  # 玩家輪廓庫與第一版對手比對（v16 專家用）
  "$PY" -u experiments/train_overlap_2026-11-17/build_profiles.py
  run_in "$N21/opp_match" "$PY" -u build_opp.py
  run_in "$N21/opp_match" "$PY" -u build_ttgt.py
  run_in "$N21/opp_match" "$PY" -u match_opp.py CAL
  run_in "$N21/opp_match" "$PY" -u match_opp.py VOPP TOPP
  run_in "$N21/opp_match" "$PY" -u match_opp.py TTGT
  run_in "$N21/opp_match" "$PY" -u analyze_opp2.py
  run_in "$N21/opp_match" "$PY" -u build_opp_feat.py
}

stage_match2() {  # 第二版比對器（需先跑 match_t1）
  run_in "$N21/match2" "$PY" -u build_holdout.py
  run_in "$N21/match2" "$PY" -u build_newfam.py
  run_in "$N21/match2" "$PY" -u run_bench.py --ntr 25000 --nev 29000 --n1 3000 --rounds 400
  run_in "$N21/match2" "$PY" -u apply_opp.py VOPP TOPP
  run_in "$N21/match2" "$PY" -u build_feat_m2.py
}

stage_m3() {  # 第三版比對器 m3（需先跑 match2；m3_work 約 12 GB）
  run_in "$M3" "$PY" -u build_hold3.py
  PY="$PY" bash "$M3/run_collect2.sh"
  (
    cd "$M3"
    export M3_V2=1
    local MODEL="$GO_DATA_ROOT/m3_work/models3_f100_lr2_lr2.pkl"
    "$PY" -u train_m3.py --blocks 0,1,2,3 --variants old --final f100_lr2 --threads 5 --tag _lr2
    for i in 0 1 2; do "$PY" -u apply3.py "$MODEL" lr2 VOPP --part $i --nparts 3; done
    "$PY" -u apply3.py "$MODEL" lr2 TOPP --part 0 --nparts 1
    "$PY" -u apply3.py merge lr2 VOPP 3
    "$PY" -u apply3.py merge lr2 TOPP 1
  )
}

stage_v17_oof() {  # real、m2vs 的驗證題 OOF（最終池與後續評估會讀）
  run_in "$N21/v17_build" "$PY" -u eval_v17_local.py
}

stage_m3_feat() {  # m3vs 題目層特徵與 m3 的 OOF（這支同時產生下游必要檔案）
  run_in "$M3" "$PY" -u eval_m3.py lr2 --variants m3,m3plc --reps 5 --threads 5
}

stage_id_data() {  # 神經辨認模型的資料子集與伺服器任務包
  "$PY" "$N21/id_model/make_test_games.py"
  run_in "$N21/id_model" "$PY" -u prepare_data.py
  run_in "$N21/id_model" "$PY" -u build_bundle.py
}

stage_id_train() {  # 手動階段：在 GPU 伺服器上訓練
  cat <<'EOF'
手動步驟（競賽時使用 RTX A6000 48 GB，訓練上限 12 小時）：
1. 把 <GO_DATA_ROOT>/server_bundles/id_model/id_model_bundle.zip 複製到 GPU 伺服器並解壓。
2. Windows：執行 setup_env.bat，之後 set HOURS=12 再執行 run_server.bat。
   Linux：pip install torch numpy，之後在解壓出的資料夾執行
          ID_BUNDLE="$PWD" HOURS=12 python code/id_run.py
3. 把產生的 id_model_result.zip 解壓到 <GO_DATA_ROOT>/server_bundles/id_model/result_server/
   （解壓後應有 result_server/id_model_result/result/id_val.npz 與 id_test.npz）。
EOF
}

stage_id_feat() {  # 辨認模型後驗轉題目層特徵（最終版用 full 模式）與 id20 的 OOF
  run_in "$N21/id_model" "$PY" -u build_id_feat.py \
    --result "$GO_DATA_ROOT/server_bundles/id_model/result_server/id_model_result/result" --mode full --out id_feat_full_server.npz
  run_in "$N21/id_model/laptop" "$PY" -u eval_id_v17.py --feat ../id_feat_full_server.npz --variants v17_id20,v17_idv1 --tag _server_full
}

stage_hd() {  # 讓先特徵與 v16b、v16r 的 OOF
  run_in "$HD" "$PY" -u prep_hd.py
  run_in "$HD" "$PY" -u eval_hd.py --base v16 --variants real b --tag _p3 --threads 4
}

stage_experts() {  # 5 個表格類專家的各折測試機率
  "$PY" -u "$N21/v17_build/build_v17.py" --out-dir "$SUB/20261121_v17_改良比對/_regress_real"
  "$PY" -u "$M3/build_v18_m3.py" --feats m3:m3vs --out-dir "$SUB/20261124_exp_m3"
  "$PY" -u "$N21/id_model/laptop/build_v18_id.py" --go --feats m2:m2vs id:opp20 \
    --id-feat "$N21/id_model/id_feat_full_server.npz" --out-dir "$SUB/20261124_exp_id20" --no-finalize --no-copy
  for v in b real; do
    "$PY" -u "$HD/build_v14b_hd.py" --variant $v --base v16 --out-dir "$SUB/20261124_exp_hd16_$v"
  done
}

stage_opp_bag() {  # 對手條件化序列模型：3 次訓練（需先跑 m3 的 apply）
  local O="$EX/next_ideas_2026-11-24/opp_bag/kg_bag_opp.py"
  "$PY" -u "$O" final --epochs 8 --d 64 --seed 0 --out "$R/kg_bag/opp_f01"
  "$PY" -u "$O" final --epochs 8 --seed 1 --out "$R/kg_bag/opp_s1"
  "$PY" -u "$O" final --epochs 8 --seed 2 --out "$R/kg_bag/opp_s2"
}

stage_final() {  # 七專家對數線性池，輸出提交檔
  "$PY" -u experiments/next_ideas_2026-11-24/multi_view/build_v18g.py opp_f01,opp_s1,opp_s2
}

if [ $# -eq 0 ] || [ "$1" = "list" ]; then
  echo "階段（依此順序執行）：$STAGES"
  exit 0
fi
for s in "$@"; do
  case " $STAGES " in *" $s "*) ;; *) echo "未知階段：$s"; exit 1 ;; esac
  log "=== 階段 $s 開始"
  "stage_$s"
  log "=== 階段 $s 完成"
done
