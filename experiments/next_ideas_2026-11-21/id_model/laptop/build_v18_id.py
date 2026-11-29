# -*- coding: utf-8 -*-
"""v18_id 建置骨架（尚未執行；伺服器 id_model_result.zip 回傳、build_id_feat.py 產生 id_feat_solo.npz、eval_id_v17.py 過門檻後才跑）。

仿 v17_build\\build_v17.py（同一組成員擬合函式：import kg_seq 的 build_blend.fit_members / feats；不修改原檔）：
v13b 的 222 維 + 可選特徵區塊（m2vs、id20、idv1 等），重新擬合 quad_b、LightGBM（3 種子）、MLP（5 種子），各折測試題機率取幾何平均，
寫成 probs_f{K}_blend.npz；再接 bag 三種子（w 預設 0.5）與 combine（τ 0.5）產生提交檔，複製到 outputs。

--feats       0 個以上的 "來源:鍵"：
                m2:m2vs   match2\\data\\opp_feat_m2.npz（鍵 m2vs 或 m2v1）
                t1:v1     opp_match\\data\\opp_feat.npz
                id:opp20  辨認模型題目層特徵（--id-feat 指定檔，預設 id_model\\id_feat_solo.npz；鍵 opp20、v1、v2、v3）
              順序即接在 222 維後的順序。預設 = v18 主候選「v17 + id20」：m2:m2vs id:opp20。
              不給任何值（--feats 後面留空）= real，迴歸檢查用，必須逐位元重現 v13b 的混合機率。
              只給 id:opp20 = 「id20 取代 m2vs」的對照版本。
題號對齊：驗證題以 val_dump 的 qid 對特徵檔的 val_qid；測試題以各折 test_probs_f{K}.npz 的 qids 對特徵檔的 test_qid。
輸出（預設）：
  <GO_DATA_ROOT>\\runs\\submit\\20261122_v18_id\\           probs_f{K}_blend / quadb / bagblend.npz、bag.log、combine.log、submission_v18_id.csv
  P\\outputs\\2026-11-22_v18_id\\                            submission_v18_id.csv 與其 SHA-256（README_v18_id.md 由人工撰寫）
安全閘：必須加 --go 才會執行；加 --dry-run 只檢查輸入檔與題號對齊，不擬合、不寫檔。
用法：python -u build_v18_id.py --dry-run
      python -u build_v18_id.py --go [--feats m2:m2vs id:opp20] [--id-feat <檔>] [--w 0.5] [--no-finalize]
      迴歸檢查：--go --feats --out-dir <GO_DATA_ROOT>\\runs\\submit\\20261122_v18_id\\_regress_real --no-copy
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[4]
KS = PROJECT / "experiments" / "kg_seq_2026-11-17"
NXT = PROJECT / "experiments" / "next_ideas_2026-11-21"
sys.path.insert(0, str(PROJECT))
from src.config import DATA_ROOT  # noqa: E402
sys.path.insert(0, str(KS))
from tools_no_throttle import no_throttle

no_throttle()
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from scipy.special import softmax

from build_blend import feats, fit_members  # 不執行 main
from katago_stack import fit_layer, layer_logits
from layer_blend import geo
from src.metric import decide_expected

PY = sys.executable
V13B = (DATA_ROOT / "runs" / "submit" / "20261117_v13b_序列模型混合")
BAG = str(DATA_ROOT / "runs" / "kg_bag" / "d64_e8_ens3")
OUT_D = (DATA_ROOT / "runs" / "submit" / "20261122_v18_id")
OUT_P = PROJECT / "outputs" / "2026-11-22_v18_id"
SUB_NAME = "submission_v18_id.csv"
ID_FEAT_DEFAULT = NXT / "id_model" / "id_feat_solo.npz"
SRC = {"t1": NXT / "opp_match" / "data" / "opp_feat.npz", "m2": NXT / "match2" / "data" / "opp_feat_m2.npz", "id": ID_FEAT_DEFAULT}
# 辨認特徵檔的鍵名與 m2/t1 檔不同：id 檔為 val_opp20 / test_opp20 / val_v1 …，與其他檔「val_<鍵>」「test_<鍵>」格式相同，所以共用同一段載入。
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:5.0f}s] {s}", flush=True)


def load_feature_blocks(specs, qid):
    """回傳 [(src, key, npz)]、驗證題區塊列表（依 qid 對齊）。檢查題號集合與唯一性。"""
    files, blocks_v = [], []
    for spec in specs:
        src, key = spec.split(":")
        of = np.load(SRC[src], allow_pickle=True)
        files.append((src, key, of))
        vq = of["val_qid"].astype(str)
        assert len(set(vq)) == len(vq) and set(vq) >= set(qid), f"{spec}：驗證題題號集合與 val_dump 不同或有重複"
        pos = {q: i for i, q in enumerate(vq)}
        blocks_v.append(of[f"val_{key}"][[pos[q] for q in qid]].astype(np.float64))
    return files, blocks_v


def fold_test_block(files, qids, k):
    blocks_t = []
    for src, key, of in files:
        tpos = {q: i for i, q in enumerate(of["test_qid"].astype(str))}
        assert set(qids) <= set(tpos), f"fold {k} 的測試題題號不在 {src} 特徵檔內"
        blocks_t.append(of[f"test_{key}"][[tpos[q] for q in qids]].astype(np.float64))
    return blocks_t


def finalize(blend_dir, w, sub_name):
    """接 bag 三種子（w）→ combine（τ 0.5）→ 提交檔。與 v17_build\\run_build.sh 的 fin 相同。"""
    blend_dir = Path(blend_dir)
    with open(blend_dir / "bag.log", "w", encoding="utf-8") as f:
        subprocess.run([PY, "-u", str(KS / "build_bag_final.py"), "--blend-dir", str(blend_dir), "--bag-dirs", BAG, "--w", str(w), "--out-dir", str(blend_dir)],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    probs = [str(blend_dir / f"probs_f{k}_bagblend.npz") for k in range(5)]
    with open(blend_dir / "combine.log", "w", encoding="utf-8") as f:
        subprocess.run([PY, "-u", str(PROJECT / "combine_submissions.py"), "--probs", *probs, "--out", str(blend_dir / sub_name), "--expect", "800", "--tau", "0.5"],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return blend_dir / sub_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", nargs="*", default=["m2:m2vs", "id:opp20"], help="來源:鍵；留空 = real（迴歸檢查）")
    ap.add_argument("--id-feat", default=str(ID_FEAT_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_D))
    ap.add_argument("--w", type=float, default=0.5, help="KataGo bag 的幾何權重（v14b 以來固定 0.5）")
    ap.add_argument("--sub-name", default=SUB_NAME)
    ap.add_argument("--no-finalize", action="store_true", help="只寫 probs_f{K}_blend / quadb，不接 bag 與 combine")
    ap.add_argument("--no-copy", action="store_true", help="不複製提交檔到 outputs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--go", action="store_true", help="安全閘：不加則什麼都不跑")
    args = ap.parse_args()
    if not (args.go or args.dry_run):
        print("骨架未啟用：加 --dry-run 檢查輸入，或確認要建置後加 --go。")
        return
    SRC["id"] = Path(args.id_feat)
    torch.set_num_threads(8)
    out = Path(args.out_dir)

    d = np.load(V13B / "val_dump.npz", allow_pickle=True)
    C, X, y, sizes, qid = d["C"], d["X"], d["y"], d["sizes"], d["qid"].astype(str)
    files, blocks_v = load_feature_blocks(args.feats, qid)
    if blocks_v:
        X = np.concatenate([X] + blocks_v, 1)
    log(f"驗證題 {len(y):,} 題，特徵 {X.shape[1]} 維（接 {args.feats or '無，real'}）")
    for k in range(5):
        t = np.load(V13B / "test_dump" / f"test_probs_f{k}.npz", allow_pickle=True)
        fold_test_block(files, t["qids"].astype(str), k)
    log("五折測試題題號對齊檢查通過")
    if args.dry_run:
        log("dry-run 結束（未擬合、未寫檔）")
        return

    out.mkdir(parents=True, exist_ok=True)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    th = fit_layer(C, (X - mu) / sd, y, "quad_b", 0.01)  # 與 katago_stack.py fit 相同（全部題目標準化、l2 0.01）
    log(f"quad_b 擬合完成，溫度 t = {th[0]:.3f}")
    predict = fit_members(feats(C, X, sizes), y)
    log("LightGBM 3 種子與 MLP 5 種子擬合完成")
    for k in range(5):
        t = np.load(V13B / "test_dump" / f"test_probs_f{k}.npz", allow_pickle=True)
        qids = t["qids"].astype(str)
        Xt = t["X"]
        blocks_t = fold_test_block(files, qids, k)
        if blocks_t:
            Xt = np.concatenate([Xt] + blocks_t, 1)
        Pq = softmax(layer_logits("quad_b", th, t["C"], (Xt - mu) / sd), axis=1)
        pg, pm = predict(feats(t["C"], Xt, t["sizes"]))
        P = geo([Pq, pg, pm])
        np.savez(out / f"probs_f{k}_blend.npz", qids=qids, probs=P, calibrated=True, katago=True)
        np.savez(out / f"probs_f{k}_quadb.npz", qids=qids, probs=Pq, calibrated=True, katago=True)
        log(f"fold {k}：{len(qids)} 題，混合與 quad_b 的決策不同 {int((decide_expected(Pq) != decide_expected(P)).sum())} 題")
    log(f"寫出 {out}")
    if args.no_finalize:
        return
    sub = finalize(out, args.w, args.sub_name)
    sha = hashlib.sha256(Path(sub).read_bytes()).hexdigest()
    log(f"提交檔 {sub}；SHA-256 {sha}")
    if not args.no_copy:
        OUT_P.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sub, OUT_P / args.sub_name)
        (OUT_P / "SHA256.txt").write_text(f"{sha}  {args.sub_name}\n特徵：{args.feats}；id 特徵檔：{args.id_feat}；bag w {args.w}\n", encoding="utf-8")
        log(f"已複製到 {OUT_P}（README_v18_id.md 請人工撰寫：結論、對 v17 的成對差、π 位移與風險）")


if __name__ == "__main__":
    main()
