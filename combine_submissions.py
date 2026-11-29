"""合併多組模型（例如 fold 0 與 fold 1 各一組）的每題校準後機率，產生最終 submission。

每組先用 make_submission.py --save-probs 產生（各自用該 fold 的模型與校準檔），本程式把機率平均後
以期望分數決策 S(k) = p_k + (p_{k-1} + p_{k+1}) / e 選等級。

用法：
  python combine_submissions.py --probs probs_fold0.npz probs_fold1.npz --out submission_rank.csv --expect 800
"""
import argparse

import numpy as np
import pandas as pd

from src.config import LEVELS
from src.metric import decide_expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=0, help="應有的題數（正式提交為 800）；0 表示不檢查")
    ap.add_argument("--tau", type=float, default=1.0,
                    help="決策前把平均機率換成 P^tau 再正規化（< 1 為軟化；11/17 驗證題巢狀交叉選到 0.5，+0.0047 ± 0.0009）")
    args = ap.parse_args()

    w = args.weights or [1.0 / len(args.probs)] * len(args.probs)
    assert len(w) == len(args.probs)
    data = [np.load(p) for p in args.probs]
    qids = data[0]["qids"]
    for p, d in zip(args.probs[1:], data[1:]):
        assert np.array_equal(d["qids"], qids), f"{p} 的題目順序與第一個檔不同"
    for p, d in zip(args.probs, data):
        if not bool(d["calibrated"]):
            print(f"注意：{p} 未經校準")
    P = sum(wi * d["probs"] for wi, d in zip(w, data))
    if not (np.isfinite(args.tau) and args.tau > 0):
        raise SystemExit(f"--tau 必須是有限的正數，收到 {args.tau}")
    if args.tau != 1.0:
        P = np.power(np.clip(P, 1e-300, None), args.tau)
        P = P / P.sum(1, keepdims=True)
        print(f"軟化 tau = {args.tau}")
    sub = pd.DataFrame({"question_id": qids, "pred_rank": [LEVELS[int(k)] for k in decide_expected(P)]})
    assert sub.question_id.is_unique, "question_id 重複"
    assert sub.pred_rank.isin(LEVELS).all(), "出現非法等級"
    if args.expect:
        assert len(sub) == args.expect, f"題數 {len(sub)}，應為 {args.expect}"
    sub.to_csv(args.out, index=False)
    print(f"寫出 {args.out}（{len(sub)} 列，{len(data)} 組模型，權重 {w}）")
    print("預測分布：", sub.pred_rank.value_counts().reindex(LEVELS, fill_value=0).to_dict())


if __name__ == "__main__":
    main()
