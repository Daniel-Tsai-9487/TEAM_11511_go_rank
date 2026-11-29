"""評估「各等級題數相等」的決策（src.metric.decide_balanced）。

分數 S 與 aggregator.py combo 相同（也看對手的 Transformer 聚合 + cosine，w = 0.5），依盤數做兩半交叉校準，
得到每題機率後比較：
  expected            ：逐題期望分數最高（目前做法）
  balanced tol=t      ：全部題目一起配對，各等級最多 ceil(n/10 × (1 + t)) 題
  balanced/n tol=t    ：依盤數分組各自配對
驗證題本身各等級題數完全相等，所以第一部分是樂觀估計；第二部分從驗證題抽 800 題、各等級比例取自
Dirichlet(α)（α 越小越不平衡），檢查測試集不平衡時是否反而扣分。

用法：
  python eval_balanced.py --folds 0 1
"""
import argparse

import numpy as np
import pandas as pd

from eval_questions import apply_calibration, fit_calibration
from src.config import NUM_CLASSES, QUESTION_SIZES, RUNS_DIR
from src.metric import GAIN, decide_balanced, decide_expected


def log_softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def calibrated_probs(fold, w=0.5):
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{fold}_questions.pkl")
    a = np.load(RUNS_DIR / "agg" / f"fold{fold}" / "val_question_logits_tf_opp.npz")
    assert (a["question_id"] == q.question_id.values.astype(str)).all()
    g = np.load(RUNS_DIR / "official_cosine" / f"fold{fold}" / "val_game_logits_best_model.npz")
    lp = dict(zip(g["gids"].tolist(), log_softmax_np(g["logits"].astype(np.float64))))
    S = w * log_softmax_np(a["logits"].astype(np.float64)) + (1 - w) * np.stack(
        [np.mean([lp[x] for x in gids], 0) for gids in q.gids.values])
    y, sizes = q.rank_id.values, q.num_games.values
    half = np.random.default_rng(0).permutation(len(q)) < len(q) // 2  # 與 combo 相同的切分
    P = np.zeros_like(S)
    for fit, ev in ((half, ~half), (~half, half)):
        for n in QUESTION_SIZES:
            f_m, e_m = fit & (sizes == n), ev & (sizes == n)
            P[e_m] = apply_calibration(S[e_m], fit_calibration(S[f_m], y[f_m]))
    return P, y, sizes


DECISIONS = [("expected", lambda P, s: decide_expected(P))] + [
    (f"balanced tol={t:g}", lambda P, s, t=t: decide_balanced(P, tol=t)) for t in (0.0, 0.1, 0.25, 0.5)] + [
    (f"balanced/n tol={t:g}", lambda P, s, t=t: decide_balanced(P, groups=s, tol=t)) for t in (0.0, 0.25)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--subset", type=int, default=800)
    args = ap.parse_args()

    data = {k: calibrated_probs(k) for k in args.folds}
    print("一、驗證題原樣（各等級題數完全相等，屬樂觀估計）")
    rows = []
    for name, dec in DECISIONS:
        r = {"決策": name}
        for k, (P, y, s) in data.items():
            g = GAIN[dec(P, s), y]
            r[f"fold{k}"] = g.mean()
            for n in QUESTION_SIZES:
                r[f"f{k}_n{n}"] = g[s == n].mean()
        r["平均"] = np.mean([r[f"fold{k}"] for k in data])
        rows.append(r)
    res = pd.DataFrame(rows)
    print(res[["決策"] + [f"fold{k}" for k in data] + ["平均"]].round(4).to_string(index=False))
    print("依盤數（各 fold 平均）：")
    for _, r in res.iterrows():
        print(f"  {r['決策']:20s} " + "  ".join(
            f"n{n} {np.mean([r[f'f{k}_n{n}'] for k in data]):.4f}" for n in QUESTION_SIZES))

    print(f"\n二、抽 {args.subset} 題、各等級比例取自 Dirichlet(α)，{args.draws} 次平均；與 expected 的差")
    rng = np.random.default_rng(1)
    for alpha in (np.inf, 50, 10, 3):
        diffs = {name: [] for name, _ in DECISIONS[1:]}
        base_scores = []
        for _ in range(args.draws):
            k = rng.choice(list(data))
            P, y, s = data[k]
            pi = np.full(NUM_CLASSES, 1 / NUM_CLASSES) if np.isinf(alpha) else rng.dirichlet(np.full(NUM_CLASSES, alpha))
            avail = np.bincount(y, minlength=NUM_CLASSES)
            cnt = np.minimum(np.round(pi * args.subset).astype(int), avail)
            idx = np.concatenate([rng.choice(np.flatnonzero(y == c), cnt[c], replace=False) for c in range(NUM_CLASSES)])
            Pi, yi, si = P[idx], y[idx], s[idx]
            b = GAIN[decide_expected(Pi), yi].mean()
            base_scores.append(b)
            for name, dec in DECISIONS[1:]:
                diffs[name].append(GAIN[dec(Pi, si), yi].mean() - b)
        a_txt = "完全平衡" if np.isinf(alpha) else f"α={alpha:g}（各等級題數相對偏差約 {np.sqrt(0.09 / (10 * alpha + 1)) / 0.1:.0%}）"
        print(f"  {a_txt}：expected 平均 {np.mean(base_scores):.4f}")
        for name, d in diffs.items():
            d = np.asarray(d)
            print(f"    {name:20s} {d.mean():+.4f}（最差 {d.min():+.4f}，扣分的比例 {np.mean(d < 0):.0%}）")


if __name__ == "__main__":
    main()
