"""KataGo 人類棋風特徵的題目層級模型：評估（eval）、擬合（fit）、套用到測試題（apply）。

題目特徵（由 katago_features.py 的輸出計算），目標玩家下的手與對手下的手各自：
  - 各棋力設定的相對 log 機率平均（每個局面先減去各設定的平均，只留「像哪個棋力」的資訊）
  - 中間設定（rank_1d）的 log 機率平均（這手有多「好猜」）
  - --phase 時再加：開局（< 60 手）、中盤（60 到 150）、終盤（≥ 150）各自的相對 log 機率投影到等級方向
    （10/15 特徵強化實驗 A：兩折都比只用前兩項好，對原 18 維成對差 +0.007、+0.008）
模型都固定正式流程的校準後 log 機率 C，KataGo 特徵只當加項：
  add      ：softmax(C + (k - 4.5) * (w · x))                       ＝ 沿等級方向平移
  add_t    ：softmax(t * C + (k - 4.5) * (w · x))                   ＝ 同上，另學溫度 t
  quad     ：softmax(t * C + (k - 4.5) * (w · x) + (k - 4.5)² * (v · x))  ＝ 再讓特徵調整分布寬窄
             （實驗 C：訓練題 600 題以上時才有幫助）
  add_full ：softmax(C + W x)                                       ＝ 每個等級各有權重
eval --refit：在子集上重新擬合校準的舊模型（每個 l2 各自的 base；子集太小，校準本身會過度擬合）。
評估：依玩家分兩半交叉（重複 5 次不同切分），期望分數決策；成對差的標準誤以玩家為群集。
（2026-10-15 更正：舊版只用第一個 l2 擬合 base，與較大 l2 的 shift 比較時高估了提升。）

正式流程：
  fit  ：用一個或多個 fold 的驗證題特徵（C 取各 fold 的正式校準）合併擬合，參數寫成 json。
  apply：讀 make_submission.py --save-probs 的各 fold 校準後機率與測試題 KataGo 特徵，輸出 <原檔名>_kg.npz
         （同樣的 qids、probs 格式，可直接交給 combine_submissions.py）。

用法：
  python katago_stack.py eval --val-fold 0 --features <GO_DATA_ROOT>\\runs\\katago\\fold0_val_s5_q600.npz --phase
  python katago_stack.py fit --folds 0 1 --features <fold0 特徵> <fold1 特徵> --phase --mode add_t --l2 0.1 --cv \\
         --out <GO_DATA_ROOT>\\runs\\katago\\katago_layer.json
  python katago_stack.py apply --layer <katago_layer.json> --features <測試題特徵> --questions <題目檔 ...> \\
         --probs probs_f0.npz probs_f1.npz

讓子資訊（11/02 訓練資料 v1.1）：fit --hd 在題目特徵後面多加 3 維（讓先比例、讓子棋比例、平均讓子數 / 9），
參數檔記下 "hd": true；apply 時從測試題 SGF 的 HD[n] 計算同樣的特徵，測試檔完全沒有 HD 時停止，改用沒有 --hd 的參數檔。
評估見 experiments/hd_v11_2026-11-02/hd_stack_eval.txt（10,000 題，quad、l2 = 0.1：對只用人類棋風 +0.0041 ± 0.0013）。

擴充特徵與加密抽樣（11/15）：fit --rich 在題目特徵後面加上各階段完整相對 logp 與每手投影的離散程度，參數檔記下 "rich": true，
apply 會照做；fit --profiles 只用特徵檔中的幾個棋力設定（apply 依參數檔自動取同樣的設定）。加密抽樣的特徵檔先用 katago_merge.py
合併（offset 代碼 1005 等），擬合用的各折與測試題代碼必須相同。評估見 experiments/katago_dense_2026-11-14/。

整盤投票（11/15）：fit --vote 再加上每盤最像哪個棋力設定的得票比例（目標與對手各 P 維），參數檔記下 "vote": true，apply 會照做。
特徵順序固定為 kata_features → rich → vote → heads → hd。評估見 experiments/question_features_2026-11-15/（留出的 fold 2、3、4：+0.0084 ± 0.0022）。

逐手模型逐盤統計（11/16）：fit --heads move_v2_e10_fixedval 再加上該模型每盤分數的跨盤統計（24 維，見 head_features），
驗證題用 runs/<run>/fold<K>/val_game_logits_best_model.npz；參數檔記下 "heads"。apply 要加 --heads-test，
每個 probs_f<K> 配同一折模型的測試題逐盤分數（train_move.py test-scores 的輸出）。評估見 experiments/kg_head_2026-11-15/。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import NUM_CLASSES, QUESTION_SIZES, RUNS_DIR
from src.metric import GAIN, decide_expected, softmax

MID_PROFILE = "rank_1d"
PHASES = [(0, 60), (60, 150), (150, 10_000)]
MODES = ("add", "add_t", "quad", "quad_b", "add_full")


def log_softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def combo_scores(q, fold, w=0.5):
    """與 aggregator.py combo 相同的組合分數 S。"""
    a = np.load(RUNS_DIR / "agg" / f"fold{fold}" / "val_question_logits_tf_opp.npz")
    zq = dict(zip(a["question_id"].tolist(), log_softmax_np(a["logits"].astype(np.float64))))
    g = np.load(RUNS_DIR / "official_cosine" / f"fold{fold}" / "val_game_logits_best_model.npz")
    lp = dict(zip(g["gids"].tolist(), log_softmax_np(g["logits"].astype(np.float64))))
    S_agg = np.stack([zq[i] for i in q.question_id])
    S_games = np.stack([np.mean([lp[x] for x in gids], 0) for gids in q.gids.values])
    return w * S_agg + (1 - w) * S_games


# ---------------------------------------------------------------- 特徵
def val_groups(q, feat):
    """驗證題：每題 [(特徵檔中的盤序號, 目標玩家執色), ...]。"""
    row_of = {int(k): i for i, k in enumerate(feat["keys"])}
    return [[(row_of[int(g)], int(c)) for g in gids] for gids, c in zip(q.gids.values, q.color.values)]


def test_groups(qids, games, feat):
    """官方格式題目：特徵檔的 key 為「題號_盤號」；games 為 src.data.read_questions 的逐盤表。"""
    row_of = {str(k): i for i, k in enumerate(feat["keys"])}
    by_q = {}
    for qid, gi, c in zip(games.question_id.astype(str), games.game_index.astype(int), games.color.astype(int)):
        key = f"{qid}_{gi}"
        if key not in row_of:
            raise SystemExit(f"KataGo 特徵檔缺少 {key}：特徵檔與題目檔不一致")
        by_q.setdefault(qid, []).append((row_of[key], c))
    return [by_q[str(q)] for q in qids]


def kata_features(feat, groups, phase=False):
    """每題：目標與對手各「P 個相對 log 機率平均 + 中間設定 log 機率平均」；phase 時再加兩側各 3 個階段投影。"""
    profiles = feat["profiles"].tolist()
    mid = profiles.index(MID_PROFILE) if MID_PROFILE in profiles else len(profiles) // 2
    logp = feat["logp"].astype(np.float64)
    rel = logp - logp.mean(1, keepdims=True)
    off, color, turn = feat["offsets"], feat["color"], feat["turn"]
    P = logp.shape[1]
    z = np.arange(P) - (P - 1) / 2
    z = z / np.sqrt((z ** 2).sum())  # 單位長度的等級方向（弱 → 強）
    X = []
    for group in groups:
        sides = {"t": [], "o": []}
        for g, c in group:
            r = np.arange(off[g], off[g + 1])
            sides["t"].append(r[color[r] == c])
            sides["o"].append(r[color[r] != c])
        base, ph = [], []
        for s in ("t", "o"):
            r = np.concatenate(sides[s])
            base.append(np.concatenate([rel[r].mean(0), [logp[r, mid].mean()]]))
            if phase:
                for lo, hi in PHASES:
                    rr = r[(turn[r] >= lo) & (turn[r] < hi)]
                    ph.append(rel[rr].mean(0) @ z if len(rr) else 0.0)  # 沒有該階段的手時填 0（中性）
        X.append(np.concatenate(base + [np.asarray(ph)]))
    return np.asarray(X)


def subset_profiles(feat, profiles):
    """只留指定的棋力設定（特徵檔的設定比需要的多時用），其餘欄位照舊。"""
    have = feat["profiles"].tolist()
    missing = [p for p in profiles if p not in have]
    if missing:
        raise SystemExit(f"特徵檔缺少棋力設定 {missing}")
    if have == list(profiles):
        return feat
    idx = [have.index(p) for p in profiles]
    names = feat.files if hasattr(feat, "files") else list(feat)
    out = {k: feat[k] for k in names if k not in ("profiles", "logp", "top", "ent")}
    out["profiles"] = np.asarray(profiles)
    out["logp"] = feat["logp"][:, idx]
    return out


def rich_features(feat, groups):
    """題目層擴充（--rich）：目標與對手各自「三個階段的完整相對 logp（各 P 維）＋每手等級投影的標準差、10% 與 90% 分位」。

    11/15 評估（experiments/katago_dense_2026-11-14/）：4 個設定、offset 0，5 折 10,000 題對現行 KataGo 層 +0.0029 ± 0.0013；
    與加密抽樣（offset 0 加 2）一起用，fold 0 加 1 為 +0.0079 ± 0.0029。
    """
    logp = feat["logp"].astype(np.float64)
    rel = logp - logp.mean(1, keepdims=True)
    P = logp.shape[1]
    z = np.arange(P) - (P - 1) / 2
    z = z / np.sqrt((z ** 2).sum())
    proj = rel @ z
    off, color, turn = feat["offsets"], feat["color"], feat["turn"]
    X = []
    for group in groups:
        row = []
        for target in (True, False):
            r = np.concatenate([np.arange(off[g], off[g + 1])[(color[off[g]:off[g + 1]] == c) == target] for g, c in group])
            for lo, hi in PHASES:
                rr = r[(turn[r] >= lo) & (turn[r] < hi)]
                row.extend(rel[rr].mean(0) if len(rr) else np.zeros(P))
            p = proj[r]
            row.extend([p.std(), np.quantile(p, 0.1), np.quantile(p, 0.9)] if len(p) else [0.0, 0.0, 0.0])
        X.append(row)
    return np.asarray(X)


def vote_features(feat, groups):
    """整盤投票（--vote）：每一盤、每一方先算各棋力設定的平均相對 logp，最高的設定算這一盤的一票；
    每題回傳目標與對手各自的 P 個設定得票比例（2P 維）。合併所有手的平均看不到「盤與盤之間」的分布，這組特徵補上這一塊。

    11/15 評估（experiments/question_features_2026-11-15/，game_dispersion.py 的 game_vote）：接在加密 + 擴充（offset 0 加 2）後面，
    探索用的 fold 0 加 1 為 +0.0126 ± 0.0029，留出的 fold 2、3、4 為 +0.0084 ± 0.0022。
    """
    logp = feat["logp"].astype(np.float64)
    rel = logp - logp.mean(1, keepdims=True)
    off, color = np.asarray(feat["offsets"], dtype=np.int64), np.asarray(feat["color"], dtype=np.int64)
    P = logp.shape[1]
    G = len(off) - 1
    idx = np.repeat(np.arange(G), np.diff(off)) * 2 + color  # 盤 × 顏色
    n = np.maximum(np.bincount(idx, minlength=2 * G), 1)
    mean = np.stack([np.bincount(idx, weights=rel[:, p], minlength=2 * G) for p in range(P)], 1) / n[:, None]
    vote = mean.argmax(1)  # 每盤每方得票的設定；該方沒有局面時平均為 0，算作第一個設定（與評估時相同）
    X = []
    for group in groups:
        g = np.asarray([x[0] for x in group], dtype=np.int64)
        c = np.asarray([x[1] for x in group], dtype=np.int64)
        row = []
        for side in (c, 1 - c):  # 目標、對手
            row.extend(np.bincount(vote[2 * g + side], minlength=P) / len(g))
        X.append(row)
    return np.asarray(X)


def head_features(game_logits):
    """逐手模型的逐盤統計（--heads）。game_logits：每題一個 (盤數, 10) 陣列，是該模型每盤「所有目標手的平均 log 機率」
    （train_move.py logits / test-scores 的輸出）。每盤先重新正規化成 log 機率 lp，再取：
      跨盤平均扣掉 10 級的平均（10 維）、每盤期望等級的平均、標準差、最低 20% 盤平均、最高 20% 盤平均（4 維）、
      每盤 argmax 等級的得票比例（10 維），共 24 維。
    與 experiments/kg_head_2026-11-15/kg_head_eval.py 的 head_features（variant all、只有目標方）相同。
    評估：10 輪逐手模型接在 v7 題目層後面（3 倍局面，m024），5 折 10,000 題 +0.0219 ± 0.0023；
    11/16 改接在 5 倍局面（m01234）之後為 +0.0239 ± 0.0024，跨折複核（留一折）+0.0230 ± 0.0027。
    """
    ranks = np.arange(NUM_CLASSES)
    X = []
    for z in game_logits:
        z = np.asarray(z, dtype=np.float64)
        lp = z - z.max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        m = lp.mean(0)
        e = np.exp(lp) @ ranks
        s = np.sort(e)
        k = max(1, int(round(len(e) / 5)))
        X.append(np.concatenate([m - m.mean(), [e.mean(), e.std(ddof=1) if len(e) > 1 else 0.0, s[:k].mean(), s[-k:].mean()],
                                 np.bincount(lp.argmax(1), minlength=NUM_CLASSES) / len(lp)]))
    return np.asarray(X)


def val_head_logits(q, run, fold):
    """驗證題：第 fold 折的模型對這一折棋局算的逐盤分數（runs/<run>/fold<fold>/val_game_logits_best_model.npz）。
    run 寫成「<run>:opp」時讀對手方的分數（val_game_logits_best_model_opp.npz，train_move.py logits --opponent 的輸出）。"""
    name, _, side = run.partition(":")
    if side not in ("", "opp"):
        raise SystemExit(f"逐盤統計來源 {run} 的寫法不對：只能是 <run> 或 <run>:opp")
    z = np.load(RUNS_DIR / name / f"fold{fold}" / f"val_game_logits_best_model{'_opp' if side else ''}.npz")
    row = {int(g): i for i, g in enumerate(z["gids"])}
    missing = [int(g) for gids in q.gids.values for g in gids if int(g) not in row]
    if missing:
        raise SystemExit(f"{run} fold {fold} 的逐盤分數缺 {len(missing)} 盤（例如 {missing[:3]}）")
    return [z["logits"][[row[int(g)] for g in gids]] for gids in q.gids.values]


def test_head_logits(path, qids):
    """測試題：train_move.py test-scores 的輸出（question_id、game_index、logits）。回傳與 qids 同順序的每題逐盤分數。"""
    z = np.load(path)
    by_q, idx_q = {}, {}
    for qid, gi, lg in zip(z["question_id"].astype(str), z["game_index"], z["logits"]):
        by_q.setdefault(qid, []).append(lg)
        idx_q.setdefault(qid, []).append(int(gi))
    missing = [x for x in qids if x not in by_q]
    if missing:
        raise SystemExit(f"{path} 缺 {len(missing)} 題（例如 {missing[:3]}）：逐盤分數檔與題目檔不一致")
    n_games = dict(zip(z["qids"].astype(str), z["num_games"].astype(int))) if "qids" in z.files else {}
    for x in qids:  # 題內盤號要剛好是 1..盤數，沒有缺盤或重複
        want = n_games.get(x, len(idx_q[x]))
        if sorted(idx_q[x]) != list(range(1, want + 1)):
            raise SystemExit(f"{path} 的 {x} 盤號不完整或重複：{sorted(idx_q[x])[:25]}（應為 1 到 {want}）")
    return [np.asarray(by_q[x]) for x in qids]


def question_features(q, feat, phase=False, rich=False, vote=False, heads=(), fold=None):
    groups = val_groups(q, feat)
    X = [kata_features(feat, groups, phase)]
    if rich:
        X.append(rich_features(feat, groups))
    if vote:
        X.append(vote_features(feat, groups))
    for run in heads or ():
        X.append(head_features(val_head_logits(q, run, fold)))
    return np.concatenate(X, 1)


def hd_features(hd_lists):
    """每題的讓子特徵：讓先（HD 1）比例、讓子棋（HD 2 到 9）比例、平均讓子數 / 9。"""
    return np.asarray([[np.mean(h == 1), np.mean(h >= 2), np.mean(h) / 9]
                       for h in (np.asarray(x) for x in hd_lists)], dtype=np.float64)


def val_hd_features(q):
    from src.config import CACHE_DIR
    hd = np.load(CACHE_DIR / "hd_v11.npy")
    return hd_features([hd[np.asarray(g)] for g in q.gids.values])


# ---------------------------------------------------------------- 模型
def fit(S, X, y, sizes, mode, l2=1e-2):
    """在子集上連同依盤數校準一起重新擬合（eval --refit 用）。"""
    n, C = S.shape
    F = X.shape[1]
    Y = np.eye(C)[y]
    ni = np.searchsorted(QUESTION_SIZES, sizes)  # 盤數組別 0..3
    G = len(QUESTION_SIZES)
    k = np.arange(C) - (C - 1) / 2
    use_S = mode != "kata"
    nW = {"base": 0, "shift": F, "full": C * F, "kata": C * F}[mode]

    def unpack(th):
        a = th[:G]
        b = th[G:G + G * C].reshape(G, C)
        W = th[G + G * C:]
        return a, b, W

    def logits(th, S, X, ni):
        a, b, W = unpack(th)
        L = (a[ni, None] * S if use_S else 0) + b[ni]
        if mode == "shift":
            L = L + (X @ W)[:, None] * k[None]
        elif mode in ("full", "kata"):
            L = L + X @ W.reshape(C, F).T
        return L

    def f(th):
        a, b, W = unpack(th)
        L = logits(th, S, X, ni)
        L = L - L.max(1, keepdims=True)
        logZ = np.log(np.exp(L).sum(1, keepdims=True))
        P = np.exp(L - logZ)
        nll = -(Y * (L - logZ)).sum() / n + l2 * ((b ** 2).sum() + (W ** 2).sum())
        R = (P - Y) / n
        ga = np.array([(R[ni == j] * S[ni == j]).sum() for j in range(G)]) if use_S else np.zeros(G)
        gb = np.stack([R[ni == j].sum(0) for j in range(G)]) + 2 * l2 * b
        if mode == "shift":
            gW = X.T @ (R @ k) + 2 * l2 * W
        elif mode in ("full", "kata"):
            gW = (R.T @ X).ravel() + 2 * l2 * W
        else:
            gW = np.zeros(0)
        return nll, np.concatenate([ga, gb.ravel(), gW])

    th0 = np.concatenate([np.ones(G) if use_S else np.zeros(G), np.zeros(G * C), np.zeros(nW)])
    th = minimize(f, th0, jac=True, method="L-BFGS-B").x
    return lambda S2, X2, s2: softmax(logits(th, S2, X2, np.searchsorted(QUESTION_SIZES, s2)))


def layer_logits(mode, th, C, X):
    K = C.shape[1]
    k = np.arange(K) - (K - 1) / 2
    F = X.shape[1]
    if mode == "add":
        return C + (X @ th)[:, None] * k[None]
    if mode == "add_t":
        return th[0] * C + (X @ th[1:])[:, None] * k[None]
    if mode == "quad":
        return th[0] * C + (X @ th[1:F + 1])[:, None] * k[None] + (X @ th[F + 1:])[:, None] * (k ** 2)[None]
    if mode == "quad_b":  # quad 再加每級截距（2026-11-17：讓各級分界不必等距）
        return (th[0] * C + (X @ th[1:F + 1])[:, None] * k[None] + (X @ th[F + 1:2 * F + 1])[:, None] * (k ** 2)[None]
                + th[None, 2 * F + 1:])
    return C + X @ th.reshape(K, F).T  # add_full


def fit_layer(C, X, y, mode, l2):
    """固定校準後 log 機率 C，擬合 KataGo 加項；回傳參數向量（溫度 t 不加正則）。"""
    n, K = C.shape
    F = X.shape[1]
    Y = np.eye(K)[y]
    k = np.arange(K) - (K - 1) / 2
    has_t = mode in ("add_t", "quad", "quad_b")
    # 每個參數的正則權重：溫度 t 不罰；quad_b 的每級截距只罰 0.01 × l2（近似不罰，只為數值穩定）
    w = np.full({"add": F, "add_t": 1 + F, "quad": 1 + 2 * F, "quad_b": 1 + 2 * F + K, "add_full": K * F}[mode], l2)
    if has_t:
        w[0] = 0.0
    if mode == "quad_b":
        w[2 * F + 1:] = 0.01 * l2

    def f(th):
        L = layer_logits(mode, th, C, X)
        L = L - L.max(1, keepdims=True)
        logZ = np.log(np.exp(L).sum(1, keepdims=True))
        R = (np.exp(L - logZ) - Y) / n
        nll = -(Y * (L - logZ)).sum() / n + (w * th ** 2).sum()
        if mode == "add":
            g = X.T @ (R @ k)
        elif mode == "add_t":
            g = np.concatenate([[(R * C).sum()], X.T @ (R @ k)])
        elif mode == "quad":
            g = np.concatenate([[(R * C).sum()], X.T @ (R @ k), X.T @ (R @ k ** 2)])
        elif mode == "quad_b":
            g = np.concatenate([[(R * C).sum()], X.T @ (R @ k), X.T @ (R @ k ** 2), R.sum(0)])
        else:
            g = (R.T @ X).ravel()
        g = g + 2 * w * th
        return nll, g

    th0 = np.zeros(len(w))
    if has_t:
        th0[0] = 1.0
    return minimize(f, th0, jac=True, method="L-BFGS-B").x


def fit_add(C, X, y, mode, l2):
    """回傳預測函式（eval 與交叉驗證用）。"""
    th = fit_layer(C, X, y, mode, l2)
    return lambda C2, X2: softmax(layer_logits(mode, th, C2, X2))


def clustered_diff(d, pid):
    dev = pd.Series(d - d.mean()).groupby(pid).sum().values
    return d.mean(), np.sqrt((dev ** 2).sum()) / len(d)


def player_splits(pid, repeats):
    players = pd.unique(pid)
    out = []
    for rep in range(repeats):
        half = set(np.random.default_rng(rep).permutation(players)[:len(players) // 2])
        m = pd.Series(pid).isin(half).values
        out.append(((m, ~m), (~m, m)))
    return out


def load_val(fold, features, phase, profiles=None, rich=False, vote=False, heads=()):
    """回傳（題目表、正式校準 log 機率 C、特徵 X、特徵檔）。profiles：只用特徵檔中的這幾個棋力設定。"""
    from eval_balanced import calibrated_probs
    feat = np.load(features, allow_pickle=True)  # 早期輸出的題號為 object 陣列
    if profiles:
        feat = subset_profiles(feat, profiles)
    q_all = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{fold}_questions.pkl")
    # 正式流程的校準：全部 2,000 題依盤數兩半交叉（與 aggregator.py combo 相同），每題取未參與擬合那一半的結果
    P_all, _, _ = calibrated_probs(fold)
    keep = q_all.question_id.isin(set(np.asarray(feat["question_ids"]).astype(str).tolist())).values
    q = q_all[keep].reset_index(drop=True)
    C = np.log(np.clip(P_all[keep], 1e-12, None))
    return q, C, question_features(q, feat, phase, rich, vote, heads, fold), feat


# ---------------------------------------------------------------- 子指令
def cmd_eval(args):
    q, C, X, feat = load_val(args.val_fold, args.features, args.phase)
    y, sizes, pid = q.rank_id.values, q.num_games.values, q.player_id.values
    print(f"{len(q)} 題，特徵 {X.shape[1]} 維，設定 {feat['profiles'].tolist()}", flush=True)

    def report(name, g, base=None):
        txt = f"{name:18s} 分數 {g.mean():.4f}  " + "  ".join(f"n{n} {g[sizes == n].mean():.4f}" for n in QUESTION_SIZES)
        if base is not None:
            m, se = clustered_diff(g - base, pid)
            txt += f"  差 {m:+.4f} ± {se:.4f}"
        print(txt, flush=True)

    splits = player_splits(pid, args.repeats)
    base = GAIN[decide_expected(np.exp(C)), y]
    print("一、固定正式校準，KataGo 特徵只當加項（差 = 與正式校準的成對差 ± 玩家群集標準誤）")
    report("正式校準", base)
    for mode in args.modes:
        for l2 in args.l2:
            gains = []
            for halves in splits:
                P = np.zeros_like(C)
                for tr, ev in halves:
                    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                    pred = fit_add(C[tr], (X[tr] - mu) / sd, y[tr], mode, l2)
                    P[ev] = pred(C[ev], (X[ev] - mu) / sd)
                gains.append(GAIN[decide_expected(P), y])
            report(f"{mode} l2={l2:g}", np.mean(gains, 0), base)

    if args.refit:
        S = combo_scores(q, args.val_fold)
        print("\n二、在子集上重新擬合校準（每個 l2 各自的 base；子集只有約 300 題可擬合，校準本身會過度擬合）")
        for l2 in args.l2:
            res = {}
            for mode in ("base", "shift", "full", "kata"):
                gains = []
                for halves in splits:
                    P = np.zeros((len(q), NUM_CLASSES))
                    for tr, ev in halves:
                        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                        pred = fit(S[tr], (X[tr] - mu) / sd, y[tr], sizes[tr], mode, l2)
                        P[ev] = pred(S[ev], (X[ev] - mu) / sd, sizes[ev])
                    gains.append(GAIN[decide_expected(P), y])
                res[mode] = np.mean(gains, 0)
                report(f"{mode} l2={l2:g}", res[mode], None if mode == "base" else res["base"])


def cmd_fit(args):
    assert len(args.folds) == len(args.features), "--folds 與 --features 數量需相同"
    parts = [load_val(k, f, args.phase, args.profiles, args.rich, args.vote, args.heads)
             for k, f in zip(args.folds, args.features)]
    feats = [p[3] for p in parts]
    profiles = feats[0]["profiles"].tolist()
    if len(set(profiles)) < 2 and (args.phase or args.rich or args.vote):  # 依實際載入的設定檢查（含特徵檔本身只有一個設定）
        raise SystemExit("--phase、--rich 與 --vote 要比較各棋力設定，至少需要兩個不同的棋力設定")
    for f in feats[1:]:
        assert (f["profiles"].tolist() == profiles and int(f["stride"]) == int(feats[0]["stride"])
                and int(f["offset"]) == int(feats[0]["offset"])), "各特徵檔的棋力設定、stride 或 offset 不同，不能合併擬合"
    C = np.concatenate([p[1] for p in parts])
    X = np.concatenate([p[2] for p in parts])
    q = pd.concat([p[0] for p in parts], ignore_index=True)
    if args.hd:
        X = np.concatenate([X, val_hd_features(q)], 1)
    y, pid = q.rank_id.values, q.player_id.values
    fold_of = np.concatenate([np.full(len(p[0]), k) for k, p in zip(args.folds, parts)])
    print(f"合併 fold {args.folds}：{len(q)} 題、{q.player_id.nunique()} 位玩家，特徵 {X.shape[1]} 維", flush=True)

    if args.cv:  # 合併後依玩家兩半交叉，分 fold 報告與正式校準的差，用來挑模式與 l2
        base = GAIN[decide_expected(np.exp(C)), y]
        splits = player_splits(pid, args.repeats)
        for mode in args.cv_modes:
            for l2 in args.cv_l2:
                gains = []
                for halves in splits:
                    P = np.zeros_like(C)
                    for tr, ev in halves:
                        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                        pred = fit_add(C[tr], (X[tr] - mu) / sd, y[tr], mode, l2)
                        P[ev] = pred(C[ev], (X[ev] - mu) / sd)
                    gains.append(GAIN[decide_expected(P), y])
                g = np.mean(gains, 0)
                txt = "  ".join(
                    "fold{} {:+.4f} ± {:.4f}".format(k, *clustered_diff(g[fold_of == k] - base[fold_of == k], pid[fold_of == k]))
                    for k in args.folds)
                m, se = clustered_diff(g - base, pid)
                print(f"  CV {mode:8s} l2={l2:<6g} 合計 {m:+.4f} ± {se:.4f}  {txt}", flush=True)

    if args.dump_val:  # 題目層混合模型（experiments/kg_seq_2026-11-17）用同一份特徵訓練
        Path(args.dump_val).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.dump_val, qid=q.question_id.astype(str).values, C=C, X=X, y=y, pid=pid.astype(str),
                 sizes=q.num_games.values.astype(int), fold=fold_of)
        print(f"寫出驗證題特徵 {args.dump_val}", flush=True)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    th = fit_layer(C, (X - mu) / sd, y, args.mode, args.l2)
    layer = {"mode": args.mode, "l2": args.l2, "phase": bool(args.phase), "rich": bool(args.rich),
             "vote": bool(args.vote), "heads": list(args.heads), "hd": bool(args.hd),
             "theta": th.tolist(),
             "mu": mu.tolist(), "sd": sd.tolist(), "profiles": profiles, "stride": int(feats[0]["stride"]),
             "offset": int(feats[0]["offset"]), "folds": list(args.folds), "features": [str(f) for f in args.features],
             "n_questions": int(len(q))}
    if args.mode in ("add_t", "quad", "quad_b"):
        print(f"溫度 t = {th[0]:.3f}", flush=True)
    if args.mode == "quad_b":
        print("每級截距 " + " ".join(f"{b:+.3f}" for b in th[-C.shape[1]:]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(layer, fh, ensure_ascii=False, indent=1)
    print(f"寫出 {args.out}（{args.mode}，l2 = {args.l2}）", flush=True)


def cmd_apply(args):
    from src.config import LEVELS
    from src.data import read_questions
    with open(args.layer, encoding="utf-8") as fh:
        layer = json.load(fh)
    feat = subset_profiles(np.load(args.features, allow_pickle=True), layer["profiles"])  # 特徵檔的設定較多時只取參數檔用的
    assert feat["profiles"].tolist() == layer["profiles"], "測試題特徵的棋力設定與參數檔不同"
    assert int(feat["stride"]) == layer["stride"] and int(feat["offset"]) == layer["offset"], "測試題特徵的抽樣方式與參數檔不同"
    _, games = read_questions(args.questions)
    th, mu, sd = np.array(layer["theta"]), np.array(layer["mu"]), np.array(layer["sd"])
    if layer.get("hd"):
        from src.go import sgf_handicap
        if not games.sgf.str.contains("HD[", regex=False).any():
            raise SystemExit("測試檔的 SGF 沒有 HD[n]，不能用含讓子特徵的參數檔；改用沒有 --hd 擬合的 katago_layer.json")
        missing = int((~games.sgf.str.contains("HD[", regex=False)).sum())
        if missing:
            print(f"提醒：{missing:,} 盤沒有 HD[n]，視為互先（HD 0）", flush=True)
        games = games.assign(hd=[sgf_handicap(s) for s in games.sgf.values])
        hd_by_q = games.groupby(games.question_id.astype(str)).hd.apply(list).to_dict()
    layer_heads = list(layer.get("heads", []))
    items = list(args.heads_test or [])
    if len(items) != len(layer_heads):
        raise SystemExit(f"參數檔用了逐盤統計 {layer_heads}，--heads-test 要各給一個「名稱=含 {{K}} 的路徑」"
                         f"（目前給了 {len(items)} 個）")
    if items and all("=" in x for x in items):  # 依名稱對應，順序寫錯也不會配錯
        pairs = dict(x.split("=", 1) for x in items)
        if sorted(pairs) != sorted(layer_heads):
            raise SystemExit(f"--heads-test 的名稱 {sorted(pairs)} 與參數檔的 heads {sorted(layer_heads)} 不同")
        head_templates = [pairs[h] for h in layer_heads]
    elif len(items) <= 1 and not any("=" in x for x in items):
        head_templates = items
    else:
        raise SystemExit(f"參數檔有 {len(layer_heads)} 組逐盤統計時，--heads-test 每一項都要寫成「名稱=路徑」"
                         f"（名稱是 {layer_heads}），避免順序填反")
    print(f"逐盤統計對應：{dict(zip(layer_heads, head_templates))}", flush=True)
    bad = [t for t in head_templates if "{K}" not in t]
    if bad:
        raise SystemExit(f"--heads-test 的路徑要含 {{K}}（第 K 折機率配第 K 折模型）：{bad}")
    fold_of = {}
    if head_templates:
        import re
        folds = args.prob_folds or []
        if folds and len(folds) != len(args.probs):
            raise SystemExit(f"--prob-folds 給了 {len(folds)} 個，--probs 有 {len(args.probs)} 個，數量要相同")
        for i, path in enumerate(args.probs):
            m = re.search(r"probs_f(\d+)", Path(path).name)
            k = folds[i] if folds else (int(m.group(1)) if m else None)
            if k is None:
                raise SystemExit(f"無法從 {path} 判斷是第幾折，請用 --prob-folds 依 --probs 的順序指定")
            fold_of[path] = k
    for path in args.probs:
        d = np.load(path)
        qids = d["qids"].astype(str)
        assert bool(d["calibrated"]), f"{path} 未經校準，不能套用"
        groups = test_groups(qids, games, feat)
        X = kata_features(feat, groups, layer["phase"])
        if layer.get("rich"):
            X = np.concatenate([X, rich_features(feat, groups)], 1)
        if layer.get("vote"):
            X = np.concatenate([X, vote_features(feat, groups)], 1)
        for template in head_templates:  # 第 k 折的機率配第 k 折模型的測試題逐盤分數（與驗證題同一個模型）
            X = np.concatenate([X, head_features(test_head_logits(template.format(K=fold_of[path]), qids))], 1)
        if layer.get("hd"):
            X = np.concatenate([X, hd_features([hd_by_q[q] for q in qids])], 1)
        C = np.log(np.clip(d["probs"].astype(np.float64), 1e-12, None))
        if args.dump_test:
            sizes_ = games.groupby(games.question_id.astype(str)).size()
            Path(args.dump_test).mkdir(parents=True, exist_ok=True)
            np.savez(Path(args.dump_test) / f"test_{Path(path).stem}.npz", qids=qids, C=C, X=X,
                     sizes=np.array([int(sizes_[x]) for x in qids]))
        P = softmax(layer_logits(layer["mode"], th, C, (X - mu) / sd))
        out = Path(path).with_name(Path(path).stem + "_kg.npz")
        np.savez(out, qids=qids, probs=P, calibrated=True, katago=True)
        before, after = decide_expected(np.exp(C)), decide_expected(P)
        dist = pd.Series([LEVELS[i] for i in after]).value_counts().reindex(LEVELS, fill_value=0).to_dict()
        print(f"{path} → {out}：{len(qids)} 題，{(before != after).sum()} 題的預測等級改變；預測分布 {dist}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("eval", help="在單一 fold 的子集上比較各模型")
    p.add_argument("--val-fold", type=int, default=0)
    p.add_argument("--features", required=True)
    p.add_argument("--phase", action="store_true", help="加入依棋局階段的特徵")
    p.add_argument("--modes", nargs="+", default=["add", "add_t", "quad", "add_full"], choices=MODES)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--l2", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0])
    p.add_argument("--refit", action="store_true", help="另外評估在子集上重新擬合校準的舊模型（base/shift/full/kata）")
    p = sub.add_parser("fit", help="合併一個或多個 fold 擬合正式參數")
    p.add_argument("--folds", nargs="+", type=int, required=True)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--phase", action="store_true")
    p.add_argument("--mode", default="add_t", choices=MODES)
    p.add_argument("--l2", type=float, default=0.1)
    p.add_argument("--cv", action="store_true", help="先做合併後的玩家兩半交叉，報告各模式與 l2")
    p.add_argument("--cv-modes", nargs="+", default=["add_t", "quad"], choices=MODES)
    p.add_argument("--cv-l2", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--hd", action="store_true", help="加入每題的讓子特徵（需要 cache/hd_v11.npy）")
    p.add_argument("--rich", action="store_true", help="加入題目層擴充特徵（各階段完整相對 logp、每手投影的離散程度）")
    p.add_argument("--vote", action="store_true", help="加入整盤投票特徵（每盤最像哪個棋力設定，目標與對手各自的得票比例）")
    p.add_argument("--heads", nargs="+", default=[],
                   help="加入逐手模型的逐盤統計（每個 run 名稱 24 維），讀 runs/<run>/fold<K>/val_game_logits_best_model.npz")
    p.add_argument("--profiles", nargs="+", default=None, help="只用特徵檔中的這幾個棋力設定（預設全部）")
    p.add_argument("--out", default=str(RUNS_DIR / "katago" / "katago_layer.json"))
    p.add_argument("--dump-val", default=None, help="另外把驗證題的 C、X 等存成 npz（題目層混合模型用）")
    p = sub.add_parser("apply", help="套用到測試題的各 fold 校準後機率")
    p.add_argument("--layer", required=True)
    p.add_argument("--features", required=True, help="katago_features.py sgf 對同一批題目檔的輸出")
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--probs", nargs="+", required=True, help="make_submission.py --save-probs 的輸出")
    p.add_argument("--heads-test", nargs="+", default=None,
                   help="參數檔有 heads 時：每組寫成「名稱=測試題逐盤分數檔路徑」，路徑用 {K} 代表折號，名稱是參數檔的 heads"
                        "（例如 move_v2_e10_fixedval=<GO_DATA_ROOT>/runs/game_heads/move_e10/test_fold{K}.npz）；"
                        "只有一組時可以只給路徑")
    p.add_argument("--dump-test", default=None, help="另外把每個 probs 檔對應的測試題 C、X 存到這個資料夾")
    p.add_argument("--prob-folds", type=int, nargs="+", default=None,
                   help="--probs 各檔對應的折號（預設從檔名 probs_f<K> 判斷）")
    args = ap.parse_args()
    from tools_no_throttle import no_throttle
    no_throttle()  # Windows 背景省電限速會讓擬合慢十幾倍（只影響本行程）
    {"eval": cmd_eval, "fit": cmd_fit, "apply": cmd_apply}[args.cmd](args)


if __name__ == "__main__":
    main()
