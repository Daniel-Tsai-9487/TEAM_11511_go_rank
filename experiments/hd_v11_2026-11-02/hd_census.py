"""訓練資料 v1.1（11/02）的讓子資訊 HD：建 gid 對 HD 的查表，並判斷讓子棋（HD 2 到 9）的 color 欄位慣例。

1. 從 v1.1 的 10 個 CSV（列順序與 v1.0 相同，gid = 依 LEVELS 串接後的列號）取出 HD，存成 cache/hd_v11.npy。
2. 讓子石是否真的沒有記錄：HD = k 的盤，前 30 手落在 Q&A 標準讓子點的比例（互先局拿同一組點對照）。
3. color 欄位慣例：逐手模型 v2 五折的驗證盤分數，每盤有「依 color 選手」（目標方）與「選另一方」（對手方）兩組。
   若讓子棋的 color 與 SGF 字母一致，目標方的預測應和互先局一樣貼近真實等級；
   若 color 是實際顏色（字母相反），目標方讀到的是對手的手，預測會偏向對手的等級，對手方反而較準。
用法：python experiments/hd_v11_2026-11-02/hd_census.py
"""
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, DATA_ROOT, LEVELS, RUNS_DIR

OUT = Path(__file__).resolve().parent
V11 = DATA_ROOT / "data" / "v1.1" / "training"
STARS = {"pd": 0, "dp": 0, "dd": 0, "pp": 0, "jj": 0, "dj": 0, "pj": 0, "jd": 0, "jp": 0}
HANDI = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj",
         7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}


def idx(p):
    return (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97)


def main():
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    hd_path = CACHE_DIR / "hd_v11.npy"
    if hd_path.exists():
        hd = np.load(hd_path)
    else:
        hd = np.concatenate([pd.read_csv(V11 / f"train_{lv}.csv", dtype=str, usecols=["sgf_content"])
                             .sgf_content.str.extract(r"HD\[(\d+)\]")[0].astype(np.int8).values for lv in LEVELS])
        np.save(hd_path, hd)
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")
    assert len(hd) == len(meta)
    out(f"HD 查表 {hd_path}：{len(hd):,} 盤；" + "、".join(f"{k} 占 {np.mean(hd == k):.2%}" for k in range(10)))

    # 2. 讓子點
    moves = np.load(CACHE_DIR / "moves.npy", mmap_mode="r")
    offs = np.load(CACHE_DIR / "offsets.npy")
    rng = np.random.default_rng(0)
    out("\n前 30 手落在 Q&A 讓子點的盤比例（每組最多抽 20,000 盤）")
    for k in [0, 1] + list(range(2, 10)):
        pts = np.array([idx(p) for p in HANDI[max(k, 4) if k < 2 else k].split()])
        g = np.flatnonzero(hd == k)
        g = rng.choice(g, min(len(g), 20000), replace=False)
        hit = np.mean([np.isin(moves[offs[x]:offs[x] + 30], pts).any() for x in g])
        first = np.mean([moves[offs[x]] in pts for x in g])
        label = f"HD {k}（用 4 子的點對照）" if k < 2 else f"HD {k}"
        out(f"  {label:<16} {len(g):>6,} 盤：前 30 手有落在讓子點 {hit:6.2%}，第一手就在讓子點 {first:6.2%}")

    # 3. color 慣例
    rows = []
    for f in range(5):
        d = RUNS_DIR / "move_v2" / f"fold{f}"
        if not (d / "val_game_logits_best_model_opp.npz").exists():  # 對手方分數只有部分折做過
            continue
        t, o = np.load(d / "val_game_logits_best_model.npz"), np.load(d / "val_game_logits_best_model_opp.npz")
        assert (t["gids"] == o["gids"]).all()
        rows.append(pd.DataFrame({"gid": t["gids"], "zt": list(t["logits"]), "zo": list(o["logits"])}))
    df = pd.concat(rows, ignore_index=True)
    sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    k = np.arange(10)
    df["Et"] = sm(np.stack(df.zt.values)) @ k
    df["Eo"] = sm(np.stack(df.zo.values)) @ k
    df["y"] = meta.rank_id.values[df.gid]
    df["color"] = meta.color.values[df.gid]
    df["hd"] = hd[df.gid]
    df["grp"] = np.where(df.hd == 0, "HD 0", np.where(df.hd == 1, "HD 1", "HD 2-9"))
    out(f"\n逐手模型 v2 五折驗證盤 {len(df):,} 盤：預測期望等級（0 = D 到 9 = 6D）與真實等級")
    out("  依 color 選手 = 目標方；選另一方 = 對手方。偏差 = 預測 − 真實，|誤差| 為平均絕對誤差")
    for gname in ("HD 0", "HD 1", "HD 2-9"):
        for c, cname in ((0, "B"), (1, "W")):
            s = df[(df.grp == gname) & (df.color == c)]
            out(f"  {gname:<7} color {cname}：{len(s):>6,} 盤  目標方 偏差 {np.mean(s.Et - s.y):+.3f} |誤差| "
                f"{np.mean(abs(s.Et - s.y)):.3f}  對手方 偏差 {np.mean(s.Eo - s.y):+.3f} |誤差| {np.mean(abs(s.Eo - s.y)):.3f}"
                f"  corr(目標方, y) {np.corrcoef(s.Et, s.y)[0, 1]:.3f}  corr(對手方, y) {np.corrcoef(s.Eo, s.y)[0, 1]:.3f}")
    out("\n依真實等級分組（HD 2-9）：目標方與對手方的平均預測")
    s = df[df.grp == "HD 2-9"]
    for r in range(10):
        q = s[s.y == r]
        if len(q):
            out(f"  {LEVELS[r]:>3}：{len(q):>5,} 盤  目標方 {q.Et.mean():.2f}  對手方 {q.Eo.mean():.2f}")
    (OUT / "hd_census.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
