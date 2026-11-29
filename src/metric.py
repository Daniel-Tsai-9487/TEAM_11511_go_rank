"""官方計分、多盤聚合與決策規則。"""
import numpy as np

from .config import NUM_CLASSES

INV_E = float(np.exp(-1.0))

# GAIN[k, y]：預測 k、真值 y 時的得分（完全正確 1、差 1 級 1/e、其餘 0）
GAIN = np.zeros((NUM_CLASSES, NUM_CLASSES))
for _k in range(NUM_CLASSES):
    for _y in range(NUM_CLASSES):
        d = abs(_k - _y)
        GAIN[_k, _y] = 1.0 if d == 0 else (INV_E if d == 1 else 0.0)


def rank_score(pred, true):
    """逐題得分。pred、true 為等級索引陣列。"""
    pred = np.asarray(pred)
    true = np.asarray(true)
    return GAIN[pred, true]


def decide_argmax(probs):
    return np.asarray(probs).argmax(-1)


def decide_expected(probs):
    """最大化期望分數：S(k) = p_k + (p_{k-1} + p_{k+1}) / e。"""
    return (np.asarray(probs) @ GAIN.T).argmax(-1)


def decide_balanced(probs, groups=None, tol=0.0):
    """在「各等級題數大致相等」的限制下，最大化全部題目的期望分數總和。

    假設測試題的 10 個等級題數相同（訓練資料每級剛好 10 萬盤，推測題目也平衡；未經證實）。
    每個等級最多 ceil(n / C × (1 + tol)) 題：tol = 0 時各級題數相等（n 可整除時），tol 越大越接近
    逐題的 decide_expected。groups 給定時（例如每題盤數），各組分開配對。"""
    from scipy.optimize import linear_sum_assignment
    probs = np.asarray(probs, dtype=np.float64)
    E = probs @ GAIN.T  # E[i, k]：第 i 題預測 k 的期望分數
    pred = np.empty(len(E), dtype=int)
    groups = np.zeros(len(E), dtype=int) if groups is None else np.asarray(groups)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        cap = int(np.ceil(len(idx) / NUM_CLASSES * (1 + tol) - 1e-9))
        cols = np.repeat(np.arange(NUM_CLASSES), cap)  # 每個等級 cap 個名額
        rows, c = linear_sum_assignment(-E[idx][:, cols])
        pred[idx[rows]] = cols[c]
    return pred


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def aggregate(game_logits, method: str, temperature: float = 1.0):
    """把同一題 N 盤的 logits (N, C) 聚合成一個機率分布 (C,)。
    mean_prob：官方 baseline（各盤 softmax 平均）
    mean_logit：logits 平均後 softmax
    sum_logprob：各盤 log softmax 相加（視為獨立證據相乘），再除以 temperature"""
    z = np.asarray(game_logits, dtype=np.float64)
    if method == "mean_prob":
        return softmax(z).mean(0)
    if method == "mean_logit":
        return softmax(z.mean(0) / temperature)
    if method == "sum_logprob":
        lp = np.log(softmax(z) + 1e-12)
        return softmax(lp.sum(0) / temperature)
    raise ValueError(method)


def summarize(pred, true, sizes):
    """總分與依盤數分組的分數、完全命中率、差 1 級內命中率。"""
    pred = np.asarray(pred)
    true = np.asarray(true)
    sizes = np.asarray(sizes)
    s = rank_score(pred, true)
    out = {
        "score": float(s.mean()),
        "exact": float((pred == true).mean()),
        "within1": float((np.abs(pred - true) <= 1).mean()),
        "n": int(len(s)),
    }
    for n in sorted(set(sizes.tolist())):
        m = sizes == n
        out[f"score_n{n}"] = float(s[m].mean())
    return out
