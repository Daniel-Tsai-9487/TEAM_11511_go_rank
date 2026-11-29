# -*- coding: utf-8 -*-
"""建立驗證題與測試題的 HD 特徵表，並確認 v13b 特徵沒有 HD。輸出 hd_feat.npz 與 prep_hd.txt。

欄位 COLS：frac1 讓先比例、frac1_signed 讓先比例 × 執色符號（白 +1、黑 -1）、cnt1 每題 HD=1 盤數、
frac2p HD>=2 比例、meanhd9 平均 HD / 9、sign 執色符號、n 盤數、frac0。
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

from src.config import CACHE_DIR, RUNS_DIR
from src.data import read_questions
from src.go import sgf_handicap

HERE = Path(__file__).resolve().parent
LINES = []


def out(s=""):
    print(s, flush=True)
    LINES.append(s)


d = np.load(str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz"), allow_pickle=True)
qid = d["qid"].astype(str)
hd = np.load(CACHE_DIR / "hd_v11.npy")
rows = {}
for k in range(5):
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{k}_questions.pkl")
    for _, r in q.iterrows():
        rows[str(r.question_id)] = (hd[np.asarray(r.gids)], int(r.color))
out(f"驗證題對得上 {sum(x in rows for x in qid)} / {len(qid)}")

# 結構檢查：v13b 參數檔
lay = json.load(open(next((DATA_ROOT / "runs" / "katago").glob("katago_layer_v13b_*.json")), encoding="utf-8"))
out(f"v13b 參數檔：hd = {lay['hd']}、特徵維度 {len(lay['mu'])}（val_dump X 維度 {d['X'].shape[1]}）、heads {lay['heads']}")


def feats(h, color):
    h = np.asarray(h)
    sign = 1.0 if color == 1 else -1.0
    f1, f2, m = float(np.mean(h == 1)), float(np.mean(h >= 2)), float(np.mean(h) / 9)
    return [f1, sign * f1, float((h == 1).sum()), f2, m, sign, float(h.size), float(np.mean(h == 0))]


COLS = ["frac1", "frac1_signed", "cnt1", "frac2p", "meanhd9", "sign", "n", "frac0"]
V = np.array([feats(*rows[x]) for x in qid])
out(f"驗證題 HD：讓先比例均值 {V[:, 0].mean():.4f}、HD>=2 比例均值 {V[:, 3].mean():.4f}、HD>=2 為 0 的題占 {(V[:, 3] == 0).mean() * 100:.1f}%")
allh = np.concatenate([rows[x][0] for x in qid])
out("驗證題盤級 HD 分布：" + str({int(a): round(float((allh == a).mean()), 4) for a in np.unique(allh)}))

T = str(DATA_ROOT / "data" / "tests" / "rank_prediction_test_%s.csv")
test, games = read_questions([T % "public", T % "private"])
games["hd"] = [sgf_handicap(s) for s in games.sgf.values]
out("測試盤 HD 分布：" + str(games.hd.value_counts(normalize=True).round(4).to_dict()))
out(f"測試題內執色是否固定：{bool((games.groupby('question_id').color.nunique() == 1).all())}")
tq = games.groupby("question_id", sort=False)
tqid = np.array(list(tq.groups.keys()))
Tt = np.array([feats(g.hd.values, int(g.color.iloc[0])) for _, g in tq])
out(f"測試題：{len(tqid)} 題，讓先比例均值 {Tt[:, 0].mean():.4f}、HD>=2 比例 {Tt[:, 3].mean():.4f}")
out("測試題 讓先比例分位 (10,25,50,75,90)：" + str(np.quantile(Tt[:, 0], [.1, .25, .5, .75, .9]).round(3)))
out("驗證題 讓先比例分位 (10,25,50,75,90)：" + str(np.quantile(V[:, 0], [.1, .25, .5, .75, .9]).round(3)))
out(f"讓先比例 = 0 的題占：測試 {(Tt[:, 0] == 0).mean():.3f}、驗證 {(V[:, 0] == 0).mean():.3f}；= 1 的題占：測試 {(Tt[:, 0] == 1).mean():.3f}、驗證 {(V[:, 0] == 1).mean():.3f}")
out(f"執色白占：測試 {(Tt[:, 5] > 0).mean():.3f}、驗證 {(V[:, 5] > 0).mean():.3f}")
out(f"每題盤數分布：測試 {pd.Series(Tt[:, 6]).value_counts(normalize=True).sort_index().round(3).to_dict()}；驗證 {pd.Series(V[:, 6]).value_counts(normalize=True).sort_index().round(3).to_dict()}")
for n in (5, 10, 15, 20):
    out(f"  N{n}：讓先比例均值 測試 {Tt[Tt[:, 6] == n, 0].mean():.3f}（{(Tt[:, 6] == n).sum()} 題）、驗證 {V[V[:, 6] == n, 0].mean():.3f}（{(V[:, 6] == n).sum()} 題）")
np.savez(HERE / "hd_feat.npz", val_qid=qid, val=V, test_qid=tqid, test=Tt, cols=np.array(COLS))
(HERE / "prep_hd.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
