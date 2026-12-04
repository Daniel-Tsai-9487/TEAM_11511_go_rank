# AI CUP 2026 圍棋競賽二：從棋譜預測玩家棋力等級（TEAM_11511）

任務：每一題給同一位玩家的 5、10、15 或 20 盤棋，預測其棋力等級（D、C、B、A、1D 到 6D 共 10 級）。計分為答對 1 分、差一級 1/e 分。

本程式庫是最終版 v18g（Public 0.7827、Private 0.7640）的資料處理、訓練與預測程式。

**本程式庫不含競賽資料、棋譜、玩家識別碼、由它們衍生的中間檔，也不含模型權重。** 競賽資料需向主辦單位取得。

## 1. 系統架構

```
官方訓練棋譜
 ├─ 基礎模型：整盤 cosine ResNet ＋ 逐手模型 ＋ 聚合 Transformer ─→ 基礎機率 C（10 維）
 ├─ KataGo 人類棋風模型逐手特徵 ─→ 題目層特徵 222 維（含 7 組逐盤分數統計）
 ├─ 對手身分比對（三代比對器與一個神經辨認模型）─→ 附加特徵
 │
 ├─ 表格類專家 5 個：每個是 quad_b、LightGBM、MLP 三者的幾何平均
 ├─ 序列模型專家 2 個：以整題棋局為輸入的 Transformer（bag5、opp）
 └─ 七專家對數線性池 ─→ 5 折平均 ─→ 軟化（τ = 0.5）─→ 取期望分數最高的等級
```

| 專家 | 輸入（C 與盤數之外） | 建置程式 | 池權重 |
|---|---|---|---:|
| real | 222 維 | `v17_build/build_v17.py`（不加 `--feats`） | -0.250 |
| m3 | 222 維 ＋ 第三版比對器 11 維（233） | `matcher_m3/build_v18_m3.py` | +0.263 |
| id20 | 222 維 ＋ 第二版比對器 11 維 ＋ 神經辨認 20 維（253） | `id_model/laptop/build_v18_id.py` | +0.255 |
| bag5 | KataGo 逐手特徵序列，5 個模型平均 | `kg_bag.py`、`kg_bag_heads.py` | +0.051 |
| opp | bag 架構 ＋ 15 維對手側向量，3 次訓練平均 | `opp_bag/kg_bag_opp.py` | +0.612 |
| v16b | 222 維 ＋ 第一版比對器 11 維 ＋ 讓先 2 維（235） | `hd_v14b/build_v14b_hd.py --variant b --base v16` | +0.814 |
| v16r | 222 維 ＋ 第一版比對器 11 維（233） | 同上，`--variant real` | -0.649 |

每折的池化為 `Q_k = softmax( Σ w_e log p_{e,k} / Σ w_e )`；5 折的 `Q_k` 取算術平均後算 `P = softmax(0.5 · log 平均)`，決策為 `argmax_k P_k + (P_{k-1} + P_{k+1}) / e`。權重以 10,000 題驗證題的 OOF 機率最小化 NLL（L2 係數 1e-3，L-BFGS-B，不限正負）。

**關於對手身分資訊**：m3、id20、v16b、v16r、opp 使用「某盤的對手是否為訓練資料中的玩家，若是則取其庫內等級」這類資訊。官方資料依目標玩家切分，沒有排除對手，許多對手本身就是訓練庫中有等級標籤的玩家。比對不使用目標玩家本人的標籤；驗證題由訓練玩家組成，所以本地驗證時會遮除目標玩家本人的輪廓與類別（仍有弱間接通道）。id20 使用神經辨認模型的 `full` 模式特徵（輸入看得到雙方棋步），其驗證端可能帶有少量目標玩家資訊，本地分數可能偏樂觀。

## 2. 安裝環境

競賽時的環境：Windows 11、Python 3.12.10、torch 2.11.0（CUDA 12.8）。神經辨認模型在另一台 Linux 或 Windows GPU 伺服器上訓練（競賽時為 Python 3.12.7、torch 2.14.1 cu126）。

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`.sh` 腳本需要 bash（Windows 用 Git Bash，Linux 直接使用）。執行前啟用虛擬環境，或用環境變數 `PY` 指定 Python。

| 環境變數 | 用途 | 預設 |
|---|---|---|
| `GO_DATA_ROOT` | 資料、快取、模型的根目錄。執行 `.sh` 腳本時必須設定 | Python 腳本未設定時用程式庫內的 `go_data/` |
| `PY` | `.sh` 腳本使用的 Python | `python` |
| `KATAGO_EXE` | KataGo 執行檔完整路徑 | `<GO_DATA_ROOT>/katago/opencl/katago.exe`（非 Windows 為 `katago`） |

## 3. 外部程式與預訓練權重

只用到一個外部預訓練模型。兩者都從 KataGo 官方 GitHub 發行頁下載（原始碼為 MIT 授權）。

| 項目 | 下載位置 | 放置位置 |
|---|---|---|
| KataGo v1.18.1 執行檔（競賽時用 `katago-v1.18.1-opencl-windows-x64.zip`） | <https://github.com/lightvector/KataGo/releases/tag/v1.18.1> | 解壓到 `<GO_DATA_ROOT>/katago/opencl/` |
| 人類棋風模型 `b18c384nbt-humanv0.bin.gz`（99,066,230 位元組） | <https://github.com/lightvector/KataGo/releases/tag/v1.15.0> | `<GO_DATA_ROOT>/katago/models/` |

KataGo 以 analysis 模式執行，`maxVisits = 1`（只取神經網路原始 policy，不做搜尋），棋力設定用 `humanSLProfile`。資料沒有規則與貼目資訊，程式假設為韓國規則、貼 6.5 目。

整盤模型的架構參考官方範例。除官方提供的競賽資料外，最終模型沒有使用其他資料集。

## 4. 資料放置

```
<GO_DATA_ROOT>/
  data/training/train_{D,C,B,A,1D,2D,3D,4D,5D,6D}.csv    官方訓練資料 v1.0（player_id, game_id, rank, color, sgf_content）
  data/v1.1/training/（同上 10 檔）                        官方訓練資料 v1.1（SGF 多了讓子資訊 HD[n]）
  data/tests/rank_prediction_test_public.csv              官方測試題（檔名需改成這兩個）
  data/tests/rank_prediction_test_private.csv
  katago/opencl/、katago/models/                          見第 3 節
  以下由程式產生：cache/、runs/、server_bundle/、server_bundles/、m3_work/
```

部分中間檔寫在程式庫內各實驗資料夾（`experiments/*/data/` 等），已列在 `.gitignore`。這些檔案是競賽資料的衍生物，請勿公開。

## 5. 執行順序與模組輸入輸出

`scripts/reproduce.sh` 依相依順序把整條流程分成階段，每個階段可單獨執行。

```bash
export GO_DATA_ROOT=/path/to/go_data
bash scripts/reproduce.sh list
bash scripts/reproduce.sh data base
```

下表的 `R` 代表 `<GO_DATA_ROOT>/runs`，路徑 `exp/` 代表 `experiments/`。

| 順序 | 階段 | 主要程式 | 主要輸入 | 主要輸出 |
|---:|---|---|---|---|
| 1 | `data` | `prepare_data.py`、`make_split.py` | 訓練 CSV v1.0 | `cache/{moves,colors,offsets}.npy`、`cache/meta.pkl`、`R/split/`（依玩家分 5 折，每折 2,000 題模擬驗證題） |
| 2 | `base` | `run_fold.sh K`：`train_rank.py`、`train_move.py`、`aggregator.py` | cache、split | `R/official_cosine/foldK/`、`R/move_v2/foldK/`、`R/agg/foldK/`（權重、驗證分數、`combo_calib_tf_opp_w50.json`） |
| 3 | `e10` | `run_e10_folds.sh`：`train_move.py` | cache、split | `R/move_v2_e10_fixedval/foldK/` |
| 4 | `test_base` | `run_submission.sh 20261104`：`train_rank.py test-scores`、`aggregator.py test-logits`、`make_submission.py` | 測試 CSV、步驟 2 權重 | `R/submit/20261104/probs_f{K}.npz`（基礎機率 C） |
| 5 | `heads` | `run_test_heads.sh`、`run_more_heads.sh`、`make_game_heads.py` | 步驟 2 到 4 | `R/game_heads/`、各折對手方驗證分數 |
| 6 | `hd_index` | `hd_census.py`、`kg_make_index.py` | 訓練 CSV v1.1、cache、split | `cache/hd_v11.npy`、`server_bundle/index.npz` |
| 7 | `katago` | `katago_features.py`、`run_katago_dense.sh`、`katago_merge.py` | 驗證題與測試題棋局、KataGo | `R/katago/dense/{fold{K}_val,test}_s5_m01234.npz`（逐手：實際著手在各棋力設定下的 log 機率、最高 log 機率、熵） |
| 8 | `kgseq` | `kg_seq.py`、`kg_to_heads.py` | 步驟 6、7 | `R/kg_seq/head_d64/`、`R/game_heads/kgseq{,_opp}/` |
| 9 | `v13b` | `build_blend.sh`：`katago_stack.py`、`build_blend.py`、`combine_submissions.py` | 步驟 4、5、7、8 | `R/submit/20261117_v13b_序列模型混合/{val_dump.npz,test_dump/}`（題目層 222 維特徵） |
| 10 | `bag` | `kg_bag.py`、`kg_bag_heads.py`、`merge_bag_seeds.py` | 步驟 5 到 7 | `R/kg_bag/{d64_e8,d64_e8_s100,d64_e8_s200,mix_0.25,heads_5f,d64_e8_ens3}/{val,test}_fold{K}.npz` |
| 11 | `match_t1` | `build_profiles.py`、`opp_match/` 各程式 | cache、split、測試 CSV | 玩家輪廓庫、`opp_match/data/opp_feat.npz`（11 維） |
| 12 | `match2` | `match2/` 各程式 | 步驟 11 | `match2/data/models.pkl`、`m2_{VOPP,TOPP}.npz`、`opp_feat_m2.npz`（11 維） |
| 13 | `m3` | `matcher_m3/`：`build_hold3.py`、`run_collect2.sh`、`train_m3.py`、`apply3.py` | 步驟 11、12 | `m3_work/models3_f100_lr2_lr2.pkl`、`matcher_m3/data/m3_lr2_{VOPP,TOPP}.npz` |
| 14 | `v17_oof` | `v17_build/eval_v17_local.py` | 步驟 9 到 12 | `v17_build/oof_v17.npz`（real 等的 OOF） |
| 15 | `m3_feat` | `matcher_m3/eval_m3.py` | 步驟 9、10、13、14 | `matcher_m3/data/opp_feat_m3_lr2.npz`、`oof_m3_lr2.npz` |
| 16 | `id_data` | `id_model/make_test_games.py`、`prepare_data.py`、`build_bundle.py` | cache、split、測試 CSV | `server_bundles/id_model/id_model_bundle.zip` |
| 17 | `id_train` | `id_model/code/id_run.py`（GPU 伺服器，手動） | 任務包 | `id_model_result.zip`（`best.pt`、`calib.json`、驗證與測試後驗） |
| 18 | `id_feat` | `build_id_feat.py --mode full`、`laptop/eval_id_v17.py` | 步驟 17 | `id_model/id_feat_full_server.npz`、`laptop/oof_id_v17_server_full.npz` |
| 19 | `hd` | `hd_v14b/prep_hd.py`、`eval_hd.py` | 步驟 6、9、11 | `hd_v14b/hd_feat.npz`、`oof_v16_{b,real}_p3.npz` |
| 20 | `experts` | `build_v17.py`、`build_v18_m3.py`、`build_v18_id.py`、`build_v14b_hd.py` | 步驟 9、12、15、18、19 | `R/submit/<各專家資料夾>/probs_f{K}_blend.npz` |
| 21 | `opp_bag` | `opp_bag/kg_bag_opp.py`（3 次） | 步驟 7、11、13 | `R/kg_bag/{opp_f01,opp_s1,opp_s2}/` |
| 22 | `final` | `multi_view/build_v18g.py` | 步驟 10、14、15、18 到 21 | `R/submit/final_v18g/submission_v18g.csv`、`pool_weights.json` |

### 重要模組

| 模組 | 功能 | 輸入 → 輸出 |
|---|---|---|
| `src/go.py` | SGF 解析、盤面重播、整盤與逐手特徵 | SGF 字串 → 棋步與執色陣列、特徵平面 |
| `src/data.py` | 棋步快取、訓練與評估用 Dataset、測試題讀取 | cache、題目表 → 張量批次 |
| `src/metric.py` | 官方計分與期望分數決策 | 機率 (n, 10) → 等級、分數 |
| `src/models.py` | 整盤 ResNet、逐手模型 | 特徵張量 → logits |
| `katago_stack.py` | 題目層特徵與 quad_b（含各級截距的二次模型） | KataGo 特徵、逐盤分數、C → 特徵矩陣與機率 |
| `exp/kg_seq_2026-11-17/build_blend.py` | quad_b、LightGBM（3 種子）、MLP（5 種子）的幾何平均 | 特徵矩陣 → 各折機率 |
| `exp/kg_seq_2026-11-17/kg_bag.py` | 題目層序列模型：每盤 2 層 Transformer，再跨盤注意力與平均池化 | 整題的 KataGo 逐手序列 → 10 級機率 |
| `exp/next_ideas_2026-11-23/matcher_m3/` | 對手比對：記號族相似度召回候選，LightGBM 排序與校準 | 逐盤對手方棋步 → 前 10 名候選與信心 |
| `exp/next_ideas_2026-11-21/id_model/code/` | 8,007 類神經辨認模型（Transformer 加雜湊 n-gram，約 97M 參數） | 一盤前 160 手 → 玩家後驗 |
| `exp/next_ideas_2026-11-24/multi_view/build_v18g.py` | 七專家池權重擬合與提交檔輸出 | 各專家 OOF 與測試機率 → 提交 CSV、權重 |

## 6. 硬體與時間

競賽時使用：筆電（Intel Core 7 240H、約 32 GB 記憶體、RTX 5060 Laptop 8 GB）、一台桌機（RTX 3060 12 GB，部分折與 KataGo 特徵）、一台 GPU 伺服器（RTX A6000 48 GB，只有神經辨認模型進入最終版）。

| 項目 | 約需時間 |
|---|---|
| `base` 每折（含降溫休息） | 11 到 12 小時，共 5 折 |
| `e10` 每折 | 7 到 8 小時 |
| `test_base` 5 折 | 約 1 小時 |
| `katago`（OpenCL，約每秒 280 到 690 次評估） | 數天 |
| `bag` 每組 5 折 | 約 30 分 |
| `opp_bag` 每次 5 折 | 約 40 到 70 分 |
| 比對器 `match_t1`、`match2`、`m3`（CPU） | 合計約 2 到 3 小時 |
| `id_train`（A6000） | 訓練 12 小時 |
| 表格類專家與其 OOF（CPU） | 每支約 4 到 30 分 |

整條流程估計約 155 到 185 GPU 小時。磁碟需求：`base` 的聚合 embedding 每折約 25 GB（該折聚合模型完成並產生分數後可刪），`m3_work` 約 12 GB。

## 7. 重現性與限制

- **最終組合層**：以競賽時保存的中間檔執行本程式庫的 `final` 階段，輸出與實際上傳的 v18g 提交檔逐位元相同。
- **整條流程沒有用本程式庫從頭重跑過。** 競賽時分多天、多台電腦執行。
- **部分指令競賽時沒有留檔**，`scripts/reproduce.sh` 依執行紀錄與程式整理，包括：`kg_seq.py` 的輪數、測試題 KataGo 特徵合併、`game_heads/cosine` 測試檔的複製、`move_v2` 第 0、1 折的對手方分數，以及 `eval_hd.py` 的輸出標籤。`mix_0.25` 與 `heads_5f` 競賽時分批訓練，腳本改為一次跑完 5 折（各折種子獨立設定，視為等價是假設）。
- **沒有存權重、需重訓的元件**：`kg_seq`、bag5 與 opp 的全部模型、各表格類專家的 quad_b、LightGBM 與 MLP、第一版比對器的信心模型。
- **重訓不會逐位元相同**：GPU 訓練使用 bf16 且未啟用決定性演算法；KataGo 設定 `nnRandomize = true` 且使用 OpenCL；LightGBM 多執行緒；中斷接續會改變資料順序。神經辨認模型的學習率排程與訓練時間上限綁定，結果也受機器速度影響。因此重訓後的池權重與少數題目的預測可能與提交檔不同。
- **隨機種子**：基礎模型 42；`kg_seq` 0；bag5 的三個成員 0、100、200，`mix_0.25` 與 `heads_5f` 為 0（每折實際種子為種子加折號）；opp 為 0、1、2；神經辨認模型與比對器留出盤 20261121。
- `kg_bag.py`、`kg_bag_heads.py`、`kg_bag_opp.py` 的 `--coords`、`--extra`、`--mf` 是未採用實驗的選項，所需的輔助模組沒有收錄，請勿使用。
- `layer_blend.py` 只有函式被使用，它的 `main()` 不屬於重現步驟。
- 資料夾名稱沿用競賽期間的實驗資料夾（含日期），程式之間依相對路徑互相匯入，請勿搬移層級。

## 8. 已存權重

下列權重與擬合參數在競賽時有保存。**未公開上傳（以競賽資料訓練，受平台保密協定限制），主辦單位審查需要時提供。**

| 項目 | 大小約 | 放置位置 |
|---|---|---|
| 整盤 cosine ResNet，5 折 | 每折 106 MB | `R/official_cosine/fold{K}/best_model.pth` |
| 逐手模型 v2，5 折 | 每折 12 MB | `R/move_v2/fold{K}/best_model.pth` |
| 逐手模型 10 epochs，5 折（含 `config.json`） | 每折 12 MB | `R/move_v2_e10_fixedval/fold{K}/` |
| 聚合 Transformer 與組合校準參數，5 折 | 每折 1.4 MB | `R/agg/fold{K}/agg_tf_opp_best.pth`、`combo_calib_tf_opp_w50.json` |
| 第二版比對器 | 1.6 MB | `exp/next_ideas_2026-11-21/match2/data/models.pkl` |
| 第三版比對器 | 3.7 MB | `<GO_DATA_ROOT>/m3_work/models3_f100_lr2_lr2.pkl` |
| 神經辨認模型 `best.pt` 與 `calib.json` | 194 MB | 伺服器任務包的 `run/train/`、`run/` |

使用已存權重時不要執行 `base` 階段（`run_fold.sh` 在缺少驗證分數檔時會重新訓練），改依 `run_fold.sh` 中的指令只跑推論部分：`train_rank.py logits`、`train_move.py logits`、`aggregator.py extract`（目標方與對手方）、`aggregator.py eval`、`aggregator.py combo`。

## 9. 在 Google Colab 上執行

**本程式庫在 Windows 上開發與執行。** 設定筆記本於 2026-12-04 在 Colab（執行階段版本 `2026.10`、CPU）實測：第 1 到 5 節從頭執行成功，包括取得程式庫、安裝套件、下載 KataGo `v1.18.1` 的 Eigen（CPU）版與 humanv0 權重，以及用手寫棋譜完成特徵抽取示範。**GPU 後端（OpenCL、CUDA）與放置競賽資料後的各階段沒有在 Colab 實測過。** 程式中 Windows 專用的部分只有防止背景降速的工具（其他系統上自動略過）與 `.bat` 檔。

設定筆記本：[`colab_setup.ipynb`](colab_setup.ipynb)（[在 Colab 開啟](https://colab.research.google.com/github/Daniel-Tsai-9487/TEAM_11511_go_rank/blob/main/colab_setup.ipynb)）。內容包含取得程式碼、安裝套件、下載引擎與外部權重、用手寫棋譜示範特徵抽取（不需競賽資料），以及放置競賽資料後的執行指令。建議執行階段版本 `2026.10`（預裝 PyTorch 2.11.0）。OpenCL 版引擎無法啟動時，筆記本可改用 KataGo v1.18.2 的 CUDA 版（v1.18.1 發行說明建議 CUDA 使用者改用此版）。

以下是筆記本採用的主要設定步驟。

1. 取得程式庫並安裝套件。保留 Colab 預裝的 torch 與 numpy；`requirements.txt` 指定的是競賽時版本。

```bash
pip install lightgbm==4.7.0 scikit-learn==1.9.1
```

2. 下載 KataGo Linux 版。競賽時用的是 OpenCL 後端；發行頁另有多種 CUDA 版本，可依 Colab 的 CUDA 版本（`nvcc --version`）挑選。以下以 OpenCL 版為例：

```bash
wget https://github.com/lightvector/KataGo/releases/download/v1.18.1/katago-v1.18.1-opencl-linux-x64.zip
unzip katago-v1.18.1-opencl-linux-x64.zip -d /content/katago
chmod +x /content/katago/katago
```

   若解出的 `katago` 是 AppImage 而因缺少 FUSE 無法執行，先執行 `./katago --appimage-extract`，再把 `KATAGO_EXE` 指向解出資料夾中的 `AppRun`。OpenCL 版需要系統有 NVIDIA 的 OpenCL 驅動；缺少時改用 CUDA 版（例如 `katago-v1.18.1-cuda12.8-cudnn9.8.0-linux-x64.zip`）。

3. 下載人類棋風模型（流程唯一需要的外部預訓練權重）：

```bash
mkdir -p /content/go_data/katago/models
wget -P /content/go_data/katago/models https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz
```

4. 依第 4 節放置競賽資料（建議放在 Google Drive 的私人資料夾再掛載），設定環境變數：

```bash
export GO_DATA_ROOT=/content/go_data
export KATAGO_EXE=/content/katago/katago
```

5. 用 `bash scripts/reproduce.sh <階段>` 執行。神經辨認模型在 Linux 上於任務包資料夾執行 `ID_BUNDLE="$PWD" HOURS=12 python code/id_run.py`。

限制：整條流程約需 155 到 185 GPU 小時與上百 GB 磁碟，超出 Colab 單次工作階段的時間與空間，適合用來執行或除錯單一階段。

## 10. 目錄結構

```
src/                                 共用模組（設定、SGF、資料、模型、計分）
*.py、run_*.sh（根目錄）               基礎模型、KataGo 特徵、題目層
scripts/reproduce.sh                  整條流程的分階段腳本
colab_setup.ipynb                     Google Colab 設定筆記本
server_katago_ft/kg_make_index.py     序列模型索引
experiments/
  hd_v11_2026-11-02/                  讓子查表
  kg_head_2026-11-15/                 逐盤分數整理
  kg_seq_2026-11-17/                  序列模型、bag、三成員混合
  train_overlap_2026-11-17/           玩家輪廓庫
  next_ideas_2026-11-20/bag_heads/    加逐盤分數輸入的 bag
  next_ideas_2026-11-21/              比對器第一、二版、v17 建置、神經辨認模型
  next_ideas_2026-11-23/matcher_m3/   比對器第三版與 m3 專家
  next_ideas_2026-11-24/              對手條件化 bag、最終組合層
  prof_2026-11-21/hd_v14b/            讓先特徵與 v16b、v16r 專家
```
