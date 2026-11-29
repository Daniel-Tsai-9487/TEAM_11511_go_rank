# -*- coding: utf-8 -*-
"""最終版 v18g 的組合層：七專家對數線性池。

專家：real、m3、id20、v16b、v16r（題目層表格類）、bag5（5 個題目層序列模型）、opp（對手條件化序列模型 3 次訓練）。
每折  Q_k = softmax( Σ w_e log p_{e,k} / Σ w_e )；5 折 Q_k 算術平均後 P = softmax(0.5 log 平均)；
決策取期望分數最高的等級（src/metric.py 的 decide_expected）。
權重 w 以 10,000 題驗證題的 OOF 機率擬合（NLL 加 L2 1e-3，L-BFGS-B，不限正負）。

本檔由競賽時的 build_v18g.py 與它匯入的 pool_eval.py 中實際用到的部分合併整理而成，計算方式沒有改動
（原版另外會載入未採用的實驗結果、做巢狀評估，並與較早的提交版本比較）。

用法：python experiments/next_ideas_2026-11-24/multi_view/build_v18g.py opp_f01,opp_s1,opp_s2 [輸出資料夾]
輸出（預設 <GO_DATA_ROOT>/runs/submit/final_v18g/）：submission_v18g.csv、pool_weights.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "untried" / "stack"))
from common import *  # noqa: E402,F401,F403  （PROJECT、B、BAG5、lg、norm、load_all、load_bag1、np、decide_expected）

import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from src.config import LEVELS, RUNS_DIR  # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
OPPDIRS = sys.argv[1].split(",")
SUB = RUNS_DIR / "submit"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else SUB / "final_v18g"

E = PROJECT / "experiments"
V17 = "next_ideas_2026-11-21/v17_build/oof_v17.npz"                            # eval_v17_local.py
IDF = "next_ideas_2026-11-21/id_model/laptop/oof_id_v17_server_full.npz"        # eval_id_v17.py --tag _server_full
M3 = "next_ideas_2026-11-23/matcher_m3/data/oof_m3_lr2.npz"                     # eval_m3.py lr2
HD = "prof_2026-11-21/hd_v14b"                                                  # eval_hd.py --base v16 --tag _p3

z0, qid, y, pid, fold, sizes, bags, bag5 = load_all()


def ld(rel, key):
    z = np.load(E / rel, allow_pickle=True)
    assert (z["y"] == y).all() and (z["fold"] == fold).all() and (z["sizes"] == sizes).all() and (z["pid"].astype(str) == pid).all(), rel
    a = z[key].astype(np.float64)
    return a / a.sum(-1, keepdims=True)


def ldh(rel):
    z = np.load(E / rel, allow_pickle=True)
    assert (z["qid"].astype(str) == qid).all(), rel
    a = z["P"].astype(np.float64)
    return lg(a / a.sum(-1, keepdims=True))


LG = {"real": lg(ld(V17, "real__orig")), "id20": lg(ld(IDF, "v17_id20__orig")), "m3": lg(ld(M3, "m3"))}
R, n, _ = LG["real"].shape
LG["bag5"] = np.broadcast_to(lg(bag5)[None], (R, n, 10))
LG["v16b"], LG["v16r"] = ldh(f"{HD}/oof_v16_b_p3.npz"), ldh(f"{HD}/oof_v16_real_p3.npz")
opp_val = np.mean([load_bag1(d, qid) for d in OPPDIRS], 0)
LG["opp"] = np.broadcast_to(lg(opp_val)[None], (R, n, 10))
Y = np.broadcast_to(y[None], (R, n))


def fit(names, tr):
    X = np.stack([LG[k][:, tr] for k in names], 0)  # (專家數, 重複次數, 題數, 10)
    yy = Y[:, tr]
    m = len(names)

    def f(w):
        Z = np.tensordot(w, X, axes=1)
        Z = Z - Z.max(-1, keepdims=True)
        lse = np.log(np.exp(Z).sum(-1))
        nll = (lse - np.take_along_axis(Z, yy[..., None], -1)[..., 0]).mean()
        P = np.exp(Z - lse[..., None])
        oh = np.zeros_like(P)
        np.put_along_axis(oh, yy[..., None], 1.0, -1)
        g = np.array([((P - oh) * X[j]).sum(-1).mean() for j in range(m)])
        return nll + 1e-3 * (w ** 2).sum(), g + 2e-3 * w

    w0 = np.full(m, 1.0 / m)
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


NAMES = ["real", "m3", "id20", "bag5", "opp", "v16b", "v16r"]
w = fit(NAMES, np.ones(n, bool))
W = dict(zip(NAMES, [float(x) for x in w]))
print("全資料權重", {k: round(v, 3) for k, v in W.items()}, "和", round(sum(W.values()), 3))

SRCS = {"real": SUB / "20261121_v17_改良比對" / "_regress_real", "m3": SUB / "20261124_exp_m3", "id20": SUB / "20261124_exp_id20",
        "v16b": SUB / "20261124_exp_hd16_b", "v16r": SUB / "20261124_exp_hd16_real"}


def bagtest(dirs, k, qids):
    s = 0
    for d in dirs:
        zz = np.load(B / d / f"test_fold{k}.npz")
        pos = {q: i for i, q in enumerate(zz["question_id"].astype(str))}
        s = s + np.exp(zz["tgt"][[pos[q] for q in qids]].astype(np.float64))
    return s / s.sum(1, keepdims=True)


def load_fold(k):
    base = np.load(SRCS["real"] / f"probs_f{k}_blend.npz", allow_pickle=True)
    qids = base["qids"].astype(str)
    out = {"real": base["probs"].astype(np.float64)}
    for nm in ("m3", "id20", "v16b", "v16r"):
        z = np.load(SRCS[nm] / f"probs_f{k}_blend.npz", allow_pickle=True)
        assert (z["qids"].astype(str) == qids).all(), (nm, k)
        out[nm] = z["probs"].astype(np.float64)
    out["bag5"] = bagtest(BAG5, k, qids)
    out["opp"] = bagtest(OPPDIRS, k, qids)
    return qids, out


FI = [load_fold(k) for k in range(5)]
qids0 = FI[0][0]
assert all((f[0] == qids0).all() for f in FI)
tot = sum(W.values())
P = norm(0.5 * lg(np.mean([norm(sum(W[nm] * lg(d[nm]) for nm in W) / tot) for _, d in FI], 0)))
dec = decide_expected(P)
sub = pd.DataFrame({"question_id": qids0, "pred_rank": [LEVELS[i] for i in dec]})
OUT.mkdir(parents=True, exist_ok=True)
sub.to_csv(OUT / "submission_v18g.csv", index=False)
(OUT / "pool_weights.json").write_text(json.dumps(W, indent=1), encoding="utf-8")
print("列數", len(sub), "；重複題號", int(sub.question_id.duplicated().sum()))
print("預測分布", sub.pred_rank.value_counts().reindex(LEVELS).tolist())
print("寫出", OUT / "submission_v18g.csv")
