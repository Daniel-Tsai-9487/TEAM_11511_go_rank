"""讀取官方訓練集，解析成棋步快取，並輸出資料檢查報告。

輸出（DATA_ROOT/cache）：
  moves.npy   int16，所有棋譜棋步串接
  colors.npy  int8，對應每手的顏色（0 黑、1 白）
  offsets.npy int64，第 g 盤棋步為 moves[offsets[g]:offsets[g+1]]
  meta.pkl    每盤一列：gid, player_id, game_id, rank, rank_id, color, n_moves, bad, sgf_hash
輸出（DATA_ROOT/runs/audit/audit.json）：資料檢查結果
"""
import hashlib
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, LEVELS, QUESTION_SIZES, RANK_TO_ID, RUNS_DIR, TRAIN_DIR
from src.go import parse_sgf


def _parse_chunk(sgfs):
    out = []
    for s in sgfs:
        m, c, bad = parse_sgf(s)
        alt = bool(len(c) < 2 or np.all(c[1:] != c[:-1]))
        out.append((m, c, bad, alt, hashlib.md5(s.encode()).hexdigest()[:16]))
    return out


def load_training():
    frames = []
    for lv in LEVELS:
        df = pd.read_csv(TRAIN_DIR / f"train_{lv}.csv", dtype=str, keep_default_na=False)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df


def main():
    t0 = time.time()
    df = load_training()
    print(f"讀入 {len(df):,} 盤，{time.time() - t0:.0f} 秒", flush=True)

    sgfs = df["sgf_content"].tolist()
    chunks = [sgfs[i:i + 5000] for i in range(0, len(sgfs), 5000)]
    with Pool(12) as pool:
        parsed = [x for part in pool.map(_parse_chunk, chunks) for x in part]
    print(f"解析完成，{time.time() - t0:.0f} 秒", flush=True)

    lens = np.array([len(p[0]) for p in parsed], dtype=np.int64)
    offsets = np.zeros(len(parsed) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    moves = np.concatenate([p[0] for p in parsed])
    colors = np.concatenate([p[1] for p in parsed])
    np.save(CACHE_DIR / "moves.npy", moves)
    np.save(CACHE_DIR / "colors.npy", colors)
    np.save(CACHE_DIR / "offsets.npy", offsets)

    meta = pd.DataFrame({
        "gid": np.arange(len(df)),
        "player_id": df["player_id"].values,
        "game_id": df["game_id"].values,
        "rank": df["rank"].values,
        "rank_id": df["rank"].map(RANK_TO_ID).values.astype(np.int8),
        "color": (df["color"] == "W").astype(np.int8).values,
        "n_moves": lens,
        "bad": np.array([p[2] for p in parsed], dtype=np.int32),
        "alternating": np.array([p[3] for p in parsed]),
        "sgf_hash": [p[4] for p in parsed],
    })
    meta.to_pickle(CACHE_DIR / "meta.pkl")
    print(f"快取寫入 {CACHE_DIR}，{time.time() - t0:.0f} 秒", flush=True)

    audit = build_audit(meta, df)
    out = RUNS_DIR / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def build_audit(meta, df):
    a = {"n_games": int(len(meta))}
    # 每位玩家的等級數與盤數
    per_player = meta.groupby("player_id").agg(n=("gid", "size"), n_ranks=("rank_id", "nunique"))
    a["n_players"] = int(len(per_player))
    a["players_multi_rank"] = int((per_player["n_ranks"] > 1).sum())
    a["games_per_player"] = per_player["n"].describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_dict()

    by_rank = {}
    pc = meta.groupby(["rank_id", "player_id", "color"]).size()
    for rid, lv in enumerate(LEVELS):
        m = meta[meta.rank_id == rid]
        g = m.groupby("player_id").size()
        pcr = pc.loc[rid]
        info = {
            "games": int(len(m)),
            "players": int(g.size),
            "games_per_player_median": float(g.median()),
            "games_per_player_max": int(g.max()),
            "black_ratio": round(float((m.color == 0).mean()), 4),
            "moves_mean": round(float(m.n_moves.mean()), 1),
            "moves_median": float(m.n_moves.median()),
            "short_games_lt30": int((m.n_moves < 30).sum()),
        }
        for n in QUESTION_SIZES:
            # 至少有一種執色達 n 盤的玩家數
            ok = pcr[pcr >= n].reset_index()["player_id"].nunique()
            info[f"players_with_{n}_same_color"] = int(ok)
        by_rank[lv] = info
    a["by_rank"] = by_rank

    a["bad_coords_games"] = int((meta.bad > 0).sum())
    a["non_alternating_games"] = int((~meta.alternating).sum())
    a["empty_games"] = int((meta.n_moves == 0).sum())

    # 重複棋譜：同一盤棋可能以兩位玩家的身分各出現一次
    dup = meta.groupby("sgf_hash").agg(cnt=("gid", "size"), ranks=("rank_id", "nunique"),
                                         players=("player_id", "nunique"))
    multi = dup[dup.cnt > 1]
    a["dup_sgf_groups"] = int(len(multi))
    a["dup_sgf_rows"] = int(multi.cnt.sum())
    a["dup_sgf_cross_player_groups"] = int((multi.players > 1).sum())
    a["dup_sgf_cross_rank_groups"] = int((multi.ranks > 1).sum())
    a["dup_sgf_max_count"] = int(dup.cnt.max())
    # 排除過短棋譜後再算一次，避免開局相同的短棋譜被誤判
    long_dup = meta[meta.n_moves >= 50].groupby("sgf_hash").size()
    a["dup_sgf_groups_len50"] = int((long_dup > 1).sum())

    # 同一 game_id 跨等級檔出現的次數（game_id 只在單檔內唯一）
    a["game_id_unique_within_rank"] = bool(not meta.duplicated(["rank_id", "game_id"]).any())
    return a


if __name__ == "__main__":
    main()
