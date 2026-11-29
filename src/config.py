"""路徑與常數。大型檔案（資料、快取、模型）一律放在 DATA_ROOT（預設 D 槽）。"""
import os
from pathlib import Path

# 資料、快取與模型的根目錄：用環境變數 GO_DATA_ROOT 指定；未設定時用程式包內的 go_data/
DATA_ROOT = Path(os.environ.get("GO_DATA_ROOT") or Path(__file__).resolve().parents[1] / "go_data")
TRAIN_DIR = DATA_ROOT / "data" / "training"
TEST_DIR = DATA_ROOT / "data" / "tests"
CACHE_DIR = DATA_ROOT / "cache"
RUNS_DIR = DATA_ROOT / "runs"

LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_ID = {lv: i for i, lv in enumerate(LEVELS)}
NUM_CLASSES = len(LEVELS)

# 官方測試題：每題 5/10/15/20 盤，各占四分之一
QUESTION_SIZES = (5, 10, 15, 20)
MAX_GAMES = 20

PASS = 361  # 虛手在棋步序列中的編碼
BOARD = 19

for _d in (CACHE_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
