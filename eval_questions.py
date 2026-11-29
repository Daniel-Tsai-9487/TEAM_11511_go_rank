"""用逐盤 logits 在模擬測試題上比較聚合方式與決策規則（不需重新訓練）。

temperature 以「題目兩折交叉」選取：一半題目選 T、另一半評分，再互換，避免同一批題目既調參又評分。

用法：python eval_questions.py --logits <npz> --val-fold 0
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import NUM_CLASSES, QUESTION_SIZES, RUNS_DIR
from src.metric import GAIN, aggregate, decide_argmax, decide_expected, summarize

TEMPS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 20]


def question_probs(q, logit_of, method, temp_by_n=None):
    probs = np.zeros((len(q), NUM_CLASSES))
    for i, (gids, n) in enumerate(zip(q.gids.values, q.num_games.values)):
        t = 1.0 if temp_by_n is None else temp_by_n[n]
        probs[i] = aggregate(np.stack([logit_of[g] for g in gids]), method, t)
    return probs


def mean_logprob(q, logit_of):
    """每題各盤 log softmax 的平均 (n, C)。"""
    out = np.zeros((len(q), NUM_CLASSES))
    for i, gids in enumerate(q.gids.values):
        z = np.stack([logit_of[g] for g in gids]).astype(np.float64)
        z = z - z.max(1, keepdims=True)
        out[i] = (z - np.log(np.exp(z).sum(1, keepdims=True))).mean(0)
    return out


def fit_calibration(S, y, l2=1e-3):
    """多項式邏輯迴歸校準：softmax(a * S + b)，學 a（純量）與 b（各等級偏移），最小化 NLL。
    用於修正模型對未見玩家的系統性等級偏移。"""
    from scipy.optimize import minimize
    n, C = S.shape
    Y = np.eye(C)[y]

    def f(w):
        a, b = w[0], w[1:]
        L = a * S + b
        L = L - L.max(1, keepdims=True)
        logZ = np.log(np.exp(L).sum(1, keepdims=True))
        P = np.exp(L - logZ)
        nll = -(Y * (L - logZ)).sum() / n + l2 * (b ** 2).sum()
        G = (P - Y) / n
        return nll, np.concatenate([[(G * S).sum()], G.sum(0) + 2 * l2 * b])

    w0 = np.concatenate([[1.0], np.zeros(C)])
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


def apply_calibration(S, w):
    from src.metric import softmax
    return softmax(w[0] * S + w[1:])


def expected_score(probs, true):
    return float((probs @ GAIN.T)[np.arange(len(true)), true].mean())


def tune_temperature(q, logit_of, method, decide):
    """依盤數各自挑 T：以決策後的實際得分為準，同分取較小的 T。"""
    best = {}
    for n in QUESTION_SIZES:
        sub = q[q.num_games == n]
        if len(sub) == 0:
            best[n] = 1.0
            continue
        scores = []
        for t in TEMPS:
            p = question_probs(sub, logit_of, method, {n: t})
            scores.append(GAIN[decide(p), sub.rank_id.values].mean())
        best[n] = TEMPS[int(np.argmax(scores))]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", required=True)
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    z = np.load(args.logits)
    logit_of = dict(zip(z["gids"].tolist(), z["logits"]))
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    true = q.rank_id.values
    sizes = q.num_games.values

    rows = []
    # 參照：最佳常數預測
    const = max(range(NUM_CLASSES), key=lambda k: GAIN[k, true].mean())
    rows.append({"method": f"constant_{const}", **summarize(np.full(len(q), const), true, sizes)})

    # 逐盤單獨判斷（不聚合）的平均得分，作為單盤能力參考
    single = np.array([GAIN[np.argmax(logit_of[g]), r] for gids, r in zip(q.gids, true) for g in gids])
    rows.append({"method": "single_game_argmax_avg", "score": float(single.mean())})

    for method in ("mean_prob", "mean_logit", "sum_logprob"):
        p = question_probs(q, logit_of, method)
        for dname, dec in (("argmax", decide_argmax), ("expected", decide_expected)):
            rows.append({"method": f"{method}+{dname}", **summarize(dec(p), true, sizes),
                         "exp_score_calib": expected_score(p, true)})

    # temperature：題目兩折交叉
    rng = np.random.default_rng(0)
    half = rng.permutation(len(q)) < len(q) // 2
    for method in ("mean_logit", "sum_logprob"):
        for dname, dec in (("argmax", decide_argmax), ("expected", decide_expected)):
            pred = np.zeros(len(q), dtype=int)
            temps = []
            for fit, ev in ((half, ~half), (~half, half)):
                tb = tune_temperature(q[fit], logit_of, method, dec)
                temps.append(tb)
                pred[ev] = dec(question_probs(q[ev], logit_of, method, tb))
            rows.append({"method": f"{method}+T(cv)+{dname}", **summarize(pred, true, sizes),
                         "temps": json.dumps(temps)})

    # 偏移校準：依盤數各自擬合（a, b），題目兩折交叉
    S = mean_logprob(q, logit_of)
    for dname, dec in (("argmax", decide_argmax), ("expected", decide_expected)):
        pred = np.zeros(len(q), dtype=int)
        for fit, ev in ((half, ~half), (~half, half)):
            for n in QUESTION_SIZES:
                f_m, e_m = fit & (sizes == n), ev & (sizes == n)
                if f_m.sum() == 0 or e_m.sum() == 0:
                    continue
                w = fit_calibration(S[f_m], true[f_m])
                pred[e_m] = dec(apply_calibration(S[e_m], w))
        rows.append({"method": f"mean_logprob+calib(cv)+{dname}", **summarize(pred, true, sizes)})

    # 用全部驗證題擬合的校準參數，供測試集推論使用（train_rank.py predict --calib）
    calib = {str(n): fit_calibration(S[sizes == n], true[sizes == n]).tolist()
             for n in QUESTION_SIZES if (sizes == n).any()}
    calib_path = str(args.logits).replace(".npz", "_calib.json")
    with open(calib_path, "w", encoding="utf-8") as fh:
        json.dump(calib, fh, indent=1)
    print(f"校準參數寫出 {calib_path}")

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    cols = ["method", "score", "exact", "within1"] + [f"score_n{n}" for n in QUESTION_SIZES]
    print(res[[c for c in cols if c in res.columns]].round(4).to_string(index=False))
    out = args.out or str(args.logits).replace(".npz", "_eval.csv")
    res.to_csv(out, index=False)
    print(f"寫出 {out}")


if __name__ == "__main__":
    main()
