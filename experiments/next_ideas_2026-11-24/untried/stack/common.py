# -*- coding: utf-8 -*-
"""stack 角度的共用載入（只讀；v18c 在 OOF 上的重現基準）。"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(PROJECT / "experiments" / "kg_seq_2026-11-17"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

from katago_stack import clustered_diff
from src.metric import GAIN, decide_expected

OOF = PROJECT / "experiments" / "next_ideas_2026-11-21" / "v17_build" / "oof_v17.npz"
B = (DATA_ROOT / "runs" / "kg_bag")
D = np.load(str(DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合" / "val_dump.npz"), allow_pickle=True)
M2 = PROJECT / "experiments" / "next_ideas_2026-11-21" / "match2" / "data" / "opp_feat_m2.npz"
BAG5 = ("d64_e8", "d64_e8_s100", "d64_e8_s200", "mix_0.25", "heads_5f")


def lg(P):
    return np.log(np.clip(P, 1e-12, None))


def norm(Z):
    Z = Z - Z.max(-1, keepdims=True)
    e = np.exp(Z)
    return e / e.sum(-1, keepdims=True)


def load_bag1(dirname, qid):
    o = np.zeros((len(qid), 10))
    pos = {q: i for i, q in enumerate(qid)}
    for k in range(5):
        z = np.load(B / dirname / f"val_fold{k}.npz")
        for q, row in zip(z["question_id"].astype(str), z["tgt"]):
            o[pos[q]] = np.exp(row)
    return o / o.sum(1, keepdims=True)


def load_all():
    z = np.load(OOF, allow_pickle=True)
    qid = D["qid"].astype(str)
    y, pid, fold, sizes = z["y"], z["pid"].astype(str), z["fold"], z["sizes"]
    bags = {d: load_bag1(d, qid) for d in BAG5}
    bag5 = np.mean([bags[d] for d in BAG5], 0)
    return z, qid, y, pid, fold, sizes, bags, bag5


def score(P, y, tau=0.5):
    """P: (R, n, 10) 或 (n, 10) 機率 -> 逐題得分（R 次重複平均）。"""
    d = decide_expected(norm(tau * lg(P)))
    g = GAIN[d, y if d.ndim == 1 else y[None]]
    return g if g.ndim == 1 else g.mean(0)


def report(name, g, ref, pid, fold, out=print):
    d = g - ref
    dm, se = clustered_diff(d, pid)
    pf = [d[fold == k].mean() for k in range(5)]
    out(f"{name}：{g.mean():.4f}，對 v18c {dm:+.4f} ± {se:.4f}；各折 " + " ".join(f"{x:+.4f}" for x in pf)
        + f"（正 {sum(x > 0 for x in pf)}/5）")
    return dm, se, pf
