"""棋步快取的讀取與 PyTorch Dataset。

Windows 的 DataLoader worker 以 spawn 啟動，Dataset 只保存路徑與索引，
大型陣列在各 worker 第一次取用時才以 memmap 開啟，避免把資料複製進每個行程。
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import CACHE_DIR
from .go import (move_features, official_rank_features, parse_sgf, perspective_rank_features, replay,
                 restore_handicap, sgf_handicap)

# 特徵種類 -> 輸入通道數
IN_CHANNELS = {"official": 500, "perspective": 501}


def game_features(states, color, features, history_length=250):
    if features == "official":
        return official_rank_features(states, history_length)
    return perspective_rank_features(states, color, history_length)


class MoveCache:
    def __init__(self, cache_dir=CACHE_DIR):
        self.cache_dir = cache_dir
        self._moves = None

    def _open(self):
        self._moves = np.load(self.cache_dir / "moves.npy", mmap_mode="r")
        self._colors = np.load(self.cache_dir / "colors.npy", mmap_mode="r")
        self._offsets = np.load(self.cache_dir / "offsets.npy")

    def game(self, gid):
        if self._moves is None:
            self._open()
        a, b = self._offsets[gid], self._offsets[gid + 1]
        return np.asarray(self._moves[a:b]), np.asarray(self._colors[a:b])

    def handicap(self, gid):
        """訓練資料 v1.1 的 HD（讓子數），由 experiments/hd_v11_2026-11-02/hd_census.py 建立的 hd_v11.npy 查表。"""
        if getattr(self, "_hd", None) is None:
            self._hd = np.load(self.cache_dir / "hd_v11.npy", mmap_mode="r")
        return int(self._hd[gid])

    def __getstate__(self):
        return {"cache_dir": self.cache_dir, "_moves": None, "_hd": None}


def load_meta():
    return pd.read_pickle(CACHE_DIR / "meta.pkl")


def read_questions(paths):
    """讀官方測試格式（可多檔），回傳 (題目表, 逐盤表)。
    逐盤表欄位：question_id、game_index（1 起算）、sgf、color（0 黑、1 白）。"""
    test = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths], ignore_index=True)
    assert test.question_id.is_unique, "題目檔中有重複的 question_id"
    rows = []
    for _, r in test.iterrows():
        n = int(r["num_games"])
        for j in range(1, n + 1):
            s = r.get(f"sgf_{j}", "")
            assert s.strip(), f"{r['question_id']} 缺少 sgf_{j}"
            c = r[f"color_{j}"].strip().upper()
            assert c in ("B", "W"), f"{r['question_id']} color_{j} = {c!r}"
            rows.append((r["question_id"], j, s, 0 if c == "B" else 1))
    games = pd.DataFrame(rows, columns=["question_id", "game_index", "sgf", "color"])
    return test, games


def save_test_scores(path, test, games, logits, **extra):
    """測試題逐盤分數的共同格式，供 make_submission.py 使用。"""
    np.savez(path, question_id=games.question_id.values.astype(str), game_index=games.game_index.values,
             logits=logits, qids=test.question_id.values.astype(str),
             num_games=test.num_games.astype(int).values, **extra)


class RankDataset(Dataset):
    """每盤棋一個樣本。features="official" 同官方 baseline（最後 250 個盤面，500 通道）；
    "perspective" 改為目標玩家視角再加執色平面（501 通道）。colors：目標玩家執色（0 黑、1 白）。"""

    def __init__(self, gids, labels, colors, features="official", history_length=250):
        self.gids = np.asarray(gids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.colors = np.asarray(colors, dtype=np.int8)
        self.features = features
        self.history_length = history_length
        self.cache = MoveCache()

    def __len__(self):
        return len(self.gids)

    def __getitem__(self, i):
        m, c = self.cache.game(int(self.gids[i]))
        states, _ = replay(m, c)
        x = game_features(states, int(self.colors[i]), self.features, self.history_length)
        return torch.from_numpy(x), int(self.labels[i]), int(self.gids[i])


def target_move_indices(colors, target_color):
    """目標玩家下的手的索引（0 起算）。"""
    return np.flatnonzero(np.asarray(colors) == target_color)


def handicap_game(m, c, tc, hd, hd_input, hd_fix):
    """讓子實驗（11/02）：hd_fix 為 "actual" 或 "letter" 時依官方 Q&A 還原讓子棋（補讓子石、黑白對調），
    值代表 CSV color 欄位的慣例（實際顏色／SGF 原始標記）；hd_input 時回傳給 move_features 的 HD，否則 None。
    兩者都關閉時盤面與正式流程相同。回傳（重播的盤面, 顏色, 目標玩家顏色, move_features 的 hd 參數）。"""
    stones = ()
    if hd_fix:
        c, tc, stones = restore_handicap(c, tc, hd, color_is_actual=hd_fix == "actual")
    states, _ = replay(m, c, stones)
    return states, c, tc, (hd if hd_input else None)


class MoveTrainDataset(Dataset):
    """逐手樣本：每盤抽 k 個目標玩家的手，回傳 (k, 30, 19, 19)。
    fixed_seed=None 時使用 torch 亂數（訓練每輪重新抽樣）；給定 fixed_seed 時依
    (fixed_seed, gid) 固定抽樣（驗證每輪使用相同著手，不受 worker 或 epoch 影響）。"""

    def __init__(self, gids, labels, colors, k=8, hist=8, last=4, hd_input=False, hd_fix=None,
                 fixed_seed=None, skip_lib=False, skip_ones=False):
        self.gids = np.asarray(gids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.colors = np.asarray(colors, dtype=np.int8)
        self.k = k
        self.hist, self.last = hist, last  # 歷史局面數與最近手數（存在物件上，Windows 的 worker 才拿得到）
        self.hd_input, self.hd_fix = hd_input, hd_fix  # 讓子實驗，見 handicap_game
        self.fixed_seed = fixed_seed
        self.skip_lib, self.skip_ones = skip_lib, skip_ones
        self.cache = MoveCache()

    def __len__(self):
        return len(self.gids)

    def __getitem__(self, i):
        g = int(self.gids[i])
        m, c = self.cache.game(g)
        tc = int(self.colors[i])
        if self.hd_input or self.hd_fix:
            states, c, tc, hd = handicap_game(m, c, tc, self.cache.handicap(g), self.hd_input, self.hd_fix)
        else:
            (states, _), hd = replay(m, c), None
        idx = target_move_indices(c, tc)
        generator = None
        if self.fixed_seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(self.fixed_seed) + g)
        pick = idx[torch.randint(len(idx), (self.k,), generator=generator).numpy()] if len(idx) < self.k \
            else idx[torch.randperm(len(idx), generator=generator)[:self.k].numpy()]
        me = 1 if tc == 0 else -1
        x = np.stack([move_features(states, m, int(t), me, self.hist, self.last, hd,
                                    self.skip_lib, self.skip_ones) for t in pick])
        return torch.from_numpy(x), int(self.labels[i])


class MoveEvalDataset(Dataset):
    """逐手推論：回傳一盤棋所有目標手（每 stride 手取一手）的特徵 (n, 30, 19, 19) 與盤序號。
    來源可以是快取（gids）或 SGF 字串（sgfs）。"""

    def __init__(self, colors, gids=None, sgfs=None, stride=1, hist=8, last=4, hd_input=False, hd_fix=None,
                 skip_lib=False, skip_ones=False):
        self.colors = np.asarray(colors, dtype=np.int8)
        self.gids = None if gids is None else np.asarray(gids, dtype=np.int64)
        self.sgfs = None if sgfs is None else list(sgfs)
        self.stride = stride
        self.hist, self.last = hist, last
        self.hd_input, self.hd_fix = hd_input, hd_fix
        self.skip_lib, self.skip_ones = skip_lib, skip_ones
        self.cache = MoveCache()

    def __len__(self):
        return len(self.colors)

    def __getitem__(self, i):
        if self.gids is not None:
            m, c = self.cache.game(int(self.gids[i]))
        else:
            m, c, _ = parse_sgf(self.sgfs[i])
        tc = int(self.colors[i])
        if self.hd_input or self.hd_fix:
            hd = self.cache.handicap(int(self.gids[i])) if self.gids is not None else sgf_handicap(self.sgfs[i])
            states, c, tc, hd = handicap_game(m, c, tc, hd, self.hd_input, self.hd_fix)
        else:
            (states, _), hd = replay(m, c), None
        idx = target_move_indices(c, tc)[::self.stride]
        me = 1 if tc == 0 else -1
        x = np.stack([move_features(states, m, int(t), me, self.hist, self.last, hd,
                                    self.skip_lib, self.skip_ones) for t in idx])
        return torch.from_numpy(x), i


def collate_moves(batch):
    """把多盤的逐手樣本串接，並記錄每個樣本屬於批次中的哪一盤。"""
    xs = [b[0] for b in batch]
    owner = torch.cat([torch.full((len(x),), b[1], dtype=torch.long) for x, b in zip(xs, batch)])
    return torch.cat(xs), owner


class SgfDataset(Dataset):
    """直接從 SGF 字串產生特徵（用於官方測試檔）。"""

    def __init__(self, sgfs, colors, features="official", history_length=250):
        self.sgfs = list(sgfs)
        self.colors = np.asarray(colors, dtype=np.int8)
        self.features = features
        self.history_length = history_length

    def __len__(self):
        return len(self.sgfs)

    def __getitem__(self, i):
        m, c, _ = parse_sgf(self.sgfs[i])
        states, _ = replay(m, c)
        x = game_features(states, int(self.colors[i]), self.features, self.history_length)
        return torch.from_numpy(x), i
