"""以官方規則檢查並計分 submission（用模擬題答案）。

用法：python score_submission.py --sub sub.csv --answers val_fold0_answers.csv
"""
import argparse

import numpy as np
import pandas as pd

from src.config import LEVELS, RANK_TO_ID
from src.metric import rank_score


def check_format(sub, expected_ids):
    assert list(sub.columns) == ["question_id", "pred_rank"], f"欄位錯誤：{list(sub.columns)}"
    assert sub.question_id.is_unique, "question_id 重複"
    assert set(sub.question_id) == set(expected_ids), "題目集合不一致（缺題或多題）"
    bad = sub[~sub.pred_rank.isin(LEVELS)]
    assert bad.empty, f"非法等級：{bad.pred_rank.unique()[:5]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--answers", required=True)
    args = ap.parse_args()
    sub = pd.read_csv(args.sub, dtype=str, keep_default_na=False)
    ans = pd.read_csv(args.answers, dtype=str)
    check_format(sub, ans.question_id)
    m = ans.merge(sub, on="question_id")
    s = rank_score(m.pred_rank.map(RANK_TO_ID).values, m["rank"].map(RANK_TO_ID).values)
    print(f"格式正確，{len(m)} 題，分數 {np.mean(s):.4f}")


if __name__ == "__main__":
    main()
