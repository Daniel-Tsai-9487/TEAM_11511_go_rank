# -*- coding: utf-8 -*-
"""v14b + HD 讓先特徵候選：仿 build_v16.py，v13b 的 222 維後面接 HD 變體（a、b、c，或 --base v16 時 v14b + t1v1 再接 HD），
重新擬合 quad_b、LightGBM（3 種子）、MLP（5 種子），各折測試題機率取幾何平均，寫成 probs_f{K}_blend.npz。

測試題 HD：由測試檔 SGF 的 HD[n]（src.go.sgf_handicap，與訓練庫 hd_v11.npy 同一支解析器的結果一致，見 prep_hd.txt 的核對）
逐盤解析，每題彙整成與驗證題相同的特徵（讓先比例、帶執色符號版本、HD=1 盤數）。執色符號：白 +1、黑 -1，
驗證題的題目 color 欄位（0 黑、1 白）與測試檔 color_j（B、W 轉 0、1）一致；測試題內每盤執色相同（prep_hd 已檢查）。
用法：python -u build_v14b_hd.py --variant b --out-dir <資料夾> [--base v16]
--variant real 不接 HD，用來做迴歸檢查（應重現 v14b 的混合機率，base v16 時重現 v16）。
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
KS = PROJECT / "experiments" / "kg_seq_2026-11-17"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(KS))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from tools_no_throttle import no_throttle

no_throttle()
import numpy as np
import torch
from scipy.special import softmax

from build_blend import feats, fit_members  # 不執行 main
from eval_hd import hd_block
from katago_stack import fit_layer, layer_logits
from layer_blend import geo
from src.metric import decide_expected

V13B = (DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合")
OPP = PROJECT / "experiments" / "next_ideas_2026-11-21" / "opp_match" / "data" / "opp_feat.npz"
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:5.0f}s] {s}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["real", "a", "b", "c"], required=True)
    ap.add_argument("--base", choices=["v14b", "v16"], default="v14b")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(V13B / "val_dump.npz", allow_pickle=True)
    C, X, y, sizes, qid = d["C"], d["X"], d["y"], d["sizes"], d["qid"].astype(str)
    h = np.load(HERE / "hd_feat.npz")
    assert (h["val_qid"].astype(str) == qid).all()
    of = np.load(OPP) if args.base == "v16" else None
    if of is not None:
        vq = of["val_qid"].astype(str)
        pos = {q: i for i, q in enumerate(vq)}
        X = np.concatenate([X, of["val_v1"][[pos[q] for q in qid]].astype(np.float64)], 1)
    Xv = np.concatenate([X, hd_block(h["val"], args.variant)], 1)
    log(f"驗證題 {len(y):,} 題，特徵 {Xv.shape[1]} 維（base {args.base}、HD 變體 {args.variant}）")
    mu, sd = Xv.mean(0), Xv.std(0) + 1e-6
    th = fit_layer(C, (Xv - mu) / sd, y, "quad_b", 0.01)
    log(f"quad_b 擬合完成，溫度 t = {th[0]:.3f}")
    predict = fit_members(feats(C, Xv, sizes), y)
    log("LightGBM 3 種子與 MLP 5 種子擬合完成")
    tpos = {q: i for i, q in enumerate(h["test_qid"].astype(str))}
    tpos_o = {q: i for i, q in enumerate(of["test_qid"].astype(str))} if of is not None else None
    for k in range(5):
        t = np.load(V13B / "test_dump" / f"test_probs_f{k}.npz", allow_pickle=True)
        qids = t["qids"].astype(str)
        assert set(qids) == set(tpos), f"fold {k} 的測試題題號與 hd_feat 不同"
        Xt = t["X"]
        if of is not None:
            Xt = np.concatenate([Xt, of["test_v1"][[tpos_o[q] for q in qids]].astype(np.float64)], 1)
        Ht = h["test"][[tpos[q] for q in qids]]
        Xt = np.concatenate([Xt, hd_block(Ht, args.variant)], 1)
        Pq = softmax(layer_logits("quad_b", th, t["C"], (Xt - mu) / sd), axis=1)
        pg, pm = predict(feats(t["C"], Xt, t["sizes"]))
        P = geo([Pq, pg, pm])
        np.savez(out / f"probs_f{k}_blend.npz", qids=qids, probs=P, calibrated=True, katago=True)
        np.savez(out / f"probs_f{k}_quadb.npz", qids=qids, probs=Pq, calibrated=True, katago=True)
        log(f"fold {k}：{len(qids)} 題，混合與 quad_b 的決策不同 {int((decide_expected(Pq) != decide_expected(P)).sum())} 題")
    log(f"寫出 {out}")


if __name__ == "__main__":
    main()
