"""合併同一批盤、不同 offset 的 KataGo 人類棋風特徵檔（加密抽樣用）。

現行特徵是 stride 5、offset 0、8 個棋力設定；加密抽樣用 run_katago_dense.sh 補抽 offset 2、4、1、3（4 個棋力設定）。
本工具把各檔同一盤的局面接在一起（依手數排序），只留共同的棋力設定，輸出與原格式相同的 npz，
可直接給 katago_stack.py 的 eval、fit、apply 使用。

輸出檔的 stride 仍是 5；offset 欄位改成代碼 1000 + Σ 2^offset（例如 offset 0 與 2 合併為 1005），
katago_stack.py 會檢查擬合用的折與測試題代碼相同，避免密度不同的檔案混用。

用法：
  python katago_merge.py --base runs/katago/fold0_val_s5.npz --extra runs/katago/dense/fold0_val_s5_o2_p4.npz \
      --out runs/katago/dense/fold0_val_s5_m02.npz
"""
import argparse

import numpy as np


def merge(base_path, extra_paths, out_path, profiles=None):
    files = [np.load(p, allow_pickle=True) for p in [base_path, *extra_paths]]  # 早期輸出的題號是 object 陣列
    keys = files[0]["keys"]
    profiles = profiles or files[-1]["profiles"].tolist()
    used, cols = [], []
    for path, f in zip([base_path, *extra_paths], files):
        if len(f["keys"]) != len(keys) or not (f["keys"] == keys).all():
            raise SystemExit(f"{path} 的盤與 {base_path} 不同，不能合併")
        if int(f["stride"]) != int(files[0]["stride"]):
            raise SystemExit(f"{path} 的 stride 與 {base_path} 不同")
        have = f["profiles"].tolist()
        missing = [p for p in profiles if p not in have]
        if missing:
            raise SystemExit(f"{path} 缺少棋力設定 {missing}")
        cols.append([have.index(p) for p in profiles])
        used.append(int(f["offset"]))
    if len(set(used)) != len(used):
        raise SystemExit(f"offset 重複：{used}")

    counts = [np.diff(f["offsets"]) for f in files]
    total = np.sum(counts, axis=0)
    offsets = np.zeros(len(keys) + 1, dtype=np.int64)
    np.cumsum(total, out=offsets[1:])
    n = int(offsets[-1])
    P = len(profiles)
    out = {"turn": np.zeros(n, files[0]["turn"].dtype), "color": np.zeros(n, files[0]["color"].dtype)}
    for name in ("logp", "top", "ent"):
        if all(name in f.files for f in files):
            out[name] = np.zeros((n, P), files[0][name].dtype)
    start = offsets[:-1].copy()
    for f, c, cnt in zip(files, cols, counts):
        within = np.arange(int(f["offsets"][-1])) - np.repeat(f["offsets"][:-1], cnt)
        dest = np.repeat(start, cnt) + within
        out["turn"][dest], out["color"][dest] = f["turn"], f["color"]
        for name in ("logp", "top", "ent"):
            if name in out:
                out[name][dest] = f[name][:, c]
        start = start + cnt
    gid = np.repeat(np.arange(len(keys)), total)
    order = np.lexsort((out["turn"], gid))  # 每盤內依手數排序
    out = {k: v[order] for k, v in out.items()}
    code = 1000 + sum(1 << o for o in used)
    extra = ({"question_ids": np.asarray(files[0]["question_ids"]).astype(str)}
             if "question_ids" in files[0].files else {})
    np.savez(out_path, keys=keys, offsets=offsets, profiles=np.asarray(profiles), stride=int(files[0]["stride"]),
             offset=code, offsets_used=np.asarray(sorted(used)), **out, **extra)
    print(f"寫出 {out_path}：{len(keys):,} 盤、{n:,} 局面（offset {sorted(used)}，代碼 {code}），棋力設定 {profiles}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="offset 0 的特徵檔（8 個設定的舊檔也可以，會只取共同的設定）")
    ap.add_argument("--extra", nargs="+", required=True, help="補抽的 offset 特徵檔")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profiles", nargs="+", default=None, help="預設用最後一個 --extra 檔的設定")
    args = ap.parse_args()
    merge(args.base, args.extra, args.out, args.profiles)


if __name__ == "__main__":
    main()
