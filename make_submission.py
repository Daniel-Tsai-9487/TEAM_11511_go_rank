"""由一個或多個模型的測試題逐盤分數（train_rank.py / train_move.py 的 test-scores 輸出）產生 submission。

流程：各模型逐盤分數取 log softmax 後加權平均（與 ensemble_logits.py 相同）→ 每題取各盤 log 機率的平均
→ 有 --calib 時依盤數套用校準（a * S + b）並用期望分數決策；沒有時取 argmax。
--calib 必須來自相同模型組合在驗證折上的 eval_questions.py 輸出（*_calib.json）。
有 --question-scores（aggregator.py test-logits 輸出）時，S = w × 題目層級 log_softmax + (1 − w) × 逐盤平均，
此時 --calib 應使用 aggregator.py combo 輸出的組合校準檔。

用法：
  python make_submission.py --scores cos.npz move.npz --calib ensemble_calib.json --out submission_rank.csv --expect 800
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import LEVELS
from src.metric import decide_argmax, decide_expected, softmax


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--question-scores", default=None,
                    help="題目層級分數（aggregator.py test-logits 輸出：qids、logits）")
    ap.add_argument("--question-weight", type=float, default=0.5,
                    help="題目層級分數的權重 w；最終 S = w * 題目層級 + (1 - w) * 逐盤平均")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=0, help="應有的題數（正式提交為 800）；0 表示不檢查")
    ap.add_argument("--save-probs", default=None,
                    help="另存每題校準後的機率（qids、probs），供 combine_submissions.py 合併多組模型")
    args = ap.parse_args()

    w = args.weights or [1.0 / len(args.scores)] * len(args.scores)
    assert len(w) == len(args.scores)
    data = [np.load(p) for p in args.scores]
    keys = [list(zip(d["question_id"], d["game_index"])) for d in data]
    for p, k in zip(args.scores[1:], keys[1:]):
        assert k == keys[0], f"{p} 的逐盤順序與第一個檔不同"
    for p, d in zip(args.scores[1:], data[1:]):
        assert np.array_equal(d["qids"], data[0]["qids"]), f"{p} 的題目與第一個檔不同"
    z = sum(wi * log_softmax(d["logits"].astype(np.float64)) for wi, d in zip(w, data))

    games = pd.DataFrame({"question_id": data[0]["question_id"]})
    qids = data[0]["qids"]
    num_games = dict(zip(qids, data[0]["num_games"]))
    calib = None
    if args.calib:
        with open(args.calib, encoding="utf-8") as fh:
            raw = json.load(fh)
        calib = {int(k): np.array(v) for k, v in raw.items() if k.isdigit()}
        if "_meta" in raw:
            print("校準檔記錄的組合：", raw["_meta"])

    qlog = None
    if args.question_scores:
        qd = np.load(args.question_scores)
        assert set(qd["qids"]) == set(qids), "題目層級分數的題目與逐盤分數不同"
        qlog = dict(zip(qd["qids"], log_softmax(qd["logits"].astype(np.float64))))
        print(f"題目層級分數 {args.question_scores}，權重 {args.question_weight}")

    lp = log_softmax(z)
    preds, probs = [], []
    for q in qids:
        idx = np.flatnonzero(games.question_id.values == q)
        assert len(idx) == num_games[q], f"{q} 盤數不符"
        s = lp[idx].mean(0)
        if qlog is not None:
            s = args.question_weight * qlog[q] + (1 - args.question_weight) * s
        if calib is None:
            p = softmax(s)
            preds.append(LEVELS[int(decide_argmax(s))])
        else:
            n = min(calib, key=lambda k: abs(k - len(idx)))
            p = softmax(calib[n][0] * s + calib[n][1:])
            preds.append(LEVELS[int(decide_expected(p))])
        probs.append(p)
    if args.save_probs:
        np.savez(args.save_probs, qids=np.asarray(qids).astype(str), probs=np.stack(probs),
                 calibrated=calib is not None)
        print(f"校準後機率寫出 {args.save_probs}")

    sub = pd.DataFrame({"question_id": qids, "pred_rank": preds})
    assert sub.question_id.is_unique, "question_id 重複"
    assert sub.pred_rank.isin(LEVELS).all(), "出現非法等級"
    if args.expect:
        assert len(sub) == args.expect, f"題數 {len(sub)}，應為 {args.expect}"
    sub.to_csv(args.out, index=False)
    print(f"寫出 {args.out}（{len(sub)} 列，模型 {len(data)} 個，權重 {w}，"
          f"{'校準 + 期望分數' if calib else 'argmax'}）")
    print("預測分布：", sub.pred_rank.value_counts().reindex(LEVELS, fill_value=0).to_dict())


if __name__ == "__main__":
    main()
