"""依玩家切分 5 折，並為每一折產生模擬測試題。

切分單位是「玩家群組」：同一盤棋若以不同玩家身分重複出現，這些玩家會被併成同一群組，
避免同一盤棋同時出現在訓練與驗證。各折依等級分層。

模擬題目：從驗證折的同一位玩家、同一執色抽 N 盤（N = 5/10/15/20），
每個（等級, N）抽 Q 題，與官方測試題同格式（question_id、num_games、sgf_1..20、color_1..20）。

輸出（DATA_ROOT/runs/split）：
  folds.csv                     player_id, group, fold
  val_fold{k}_questions.pkl     question_id, num_games, color, rank_id, gids
  val_fold{k}_questions.csv     官方測試題格式
  val_fold{k}_answers.csv       question_id, rank
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, LEVELS, MAX_GAMES, NUM_CLASSES, QUESTION_SIZES, RUNS_DIR, TRAIN_DIR

SPLIT_DIR = RUNS_DIR / "split"


def player_groups(meta, min_moves=50):
    """以共用棋譜（長度 >= min_moves）把玩家連成群組（union-find）。"""
    players = meta["player_id"].unique()
    idx = {p: i for i, p in enumerate(players)}
    parent = np.arange(len(players))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    m = meta[meta.n_moves >= min_moves]
    dup = m[m.duplicated("sgf_hash", keep=False)]
    for _, g in dup.groupby("sgf_hash")["player_id"]:
        ps = [idx[p] for p in g.unique()]
        r0 = find(ps[0])
        for p in ps[1:]:
            r = find(p)
            if r != r0:
                parent[r] = r0
    roots = np.array([find(i) for i in range(len(players))])
    return pd.Series(roots, index=players, name="group")


def stratified_group_folds(groups_df, n_folds, seed):
    """依等級分層、以群組為單位分折（不依賴 scikit-learn，其 DLL 會被系統原則封鎖）。
    每個等級內把群組依盤數由多到少排序（同盤數隨機），逐一分給目前盤數最少的折。
    groups_df：index 為 group，欄位 rank_id、n_games。回傳 group -> fold。"""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for _, g in groups_df.groupby("rank_id"):
        g = g.assign(_r=rng.random(len(g))).sort_values(["n_games", "_r"], ascending=[False, True])
        load = np.zeros(n_folds)
        count = np.zeros(n_folds)
        for grp, n in zip(g.index, g.n_games):
            k = int(np.lexsort((count, load))[0])
            fold_of[grp] = k
            load[k] += n
            count[k] += 1
    return pd.Series(fold_of, name="fold")


def make_questions(meta_fold, q_per_cell, rng, prefix):
    rows = []
    qn = 0
    pc = meta_fold.groupby(["rank_id", "player_id", "color"])["gid"].apply(np.array)
    for rid in range(NUM_CLASSES):
        if rid not in pc.index.get_level_values(0):
            continue
        cells = pc.loc[rid]
        for n in QUESTION_SIZES:
            cand = [(k, v) for k, v in cells.items() if len(v) >= n]
            if not cand:
                continue
            # 優先讓每位玩家只出一題；候選不足時才重複使用玩家（抽不同棋譜）
            order = rng.permutation(len(cand))
            picks = [cand[i] for i in order[:q_per_cell]]
            while len(picks) < q_per_cell:
                picks.append(cand[rng.integers(len(cand))])
            for (pid, color), gids in picks:
                qn += 1
                chosen = rng.choice(gids, size=n, replace=False)
                rows.append({
                    "question_id": f"{prefix}_q_{qn:05d}",
                    "num_games": n,
                    "color": int(color),
                    "rank_id": rid,
                    "player_id": pid,
                    "gids": chosen.astype(np.int64),
                })
    q = pd.DataFrame(rows)
    return q.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def to_official_csv(q, sgf_by_gid):
    out = {"question_id": q.question_id, "num_games": q.num_games}
    sgf_cols, color_cols = {}, {}
    for j in range(MAX_GAMES):
        sgf_cols[f"sgf_{j + 1}"] = [sgf_by_gid[g[j]] if j < len(g) else "" for g in q.gids]
        color_cols[f"color_{j + 1}"] = [("B" if c == 0 else "W") if j < len(g) else ""
                                        for g, c in zip(q.gids, q.color)]
    out.update(sgf_cols)
    out.update(color_cols)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--q-per-cell", type=int, default=50, help="每個（等級, 盤數）的題數")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")
    groups = player_groups(meta)
    meta["group"] = meta["player_id"].map(groups)

    # 以玩家等級分層（資料檢查顯示每位玩家只屬於一個等級）
    ppl = meta.groupby("player_id").agg(group=("group", "first"), rank_id=("rank_id", "first"),
                                        n_games=("gid", "size"))
    grp = ppl.groupby("group").agg(rank_id=("rank_id", lambda s: s.mode().iloc[0]),
                                   n_games=("n_games", "sum"))
    ppl["fold"] = ppl["group"].map(stratified_group_folds(grp, args.folds, args.seed))
    ppl[["group", "fold"]].to_csv(SPLIT_DIR / "folds.csv")
    meta["fold"] = meta["player_id"].map(ppl["fold"])

    print("各折盤數：", meta.groupby("fold").size().to_dict())
    print("各折玩家數：", ppl.groupby("fold").size().to_dict())
    print("最大玩家群組的玩家數：", int(groups.value_counts().max()))

    sgf = pd.concat([pd.read_csv(TRAIN_DIR / f"train_{lv}.csv", usecols=["sgf_content"], dtype=str)
                     for lv in LEVELS], ignore_index=True)["sgf_content"].values

    summary = {}
    for k in range(args.folds):
        rng = np.random.default_rng(args.seed + k)
        q = make_questions(meta[meta.fold == k], args.q_per_cell, rng, f"val{k}")
        q.to_pickle(SPLIT_DIR / f"val_fold{k}_questions.pkl")
        to_official_csv(q, sgf).to_csv(SPLIT_DIR / f"val_fold{k}_questions.csv", index=False)
        pd.DataFrame({"question_id": q.question_id, "rank": [LEVELS[r] for r in q.rank_id]}) \
            .to_csv(SPLIT_DIR / f"val_fold{k}_answers.csv", index=False)
        reuse = int(q.duplicated(["player_id", "color", "num_games"]).sum())
        summary[k] = {"questions": int(len(q)), "players": int(q.player_id.nunique()),
                      "reused_player_cells": reuse}
        print(f"fold {k}: {summary[k]}", flush=True)
    (SPLIT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
