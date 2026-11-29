# -*- coding: utf-8 -*-
"""逐盤序列模型：直接讀 KataGo 人類棋風模型在每一手、4 個棋力設定下的落子機率，預測目標玩家的等級。

目前題目層吃的是這些逐手機率的手工統計（平均、整盤投票等）。這裡改成學出來的聚合：
  每個局面 9 個特徵：4 個棋力設定的實際落子 log 機率扣掉平均（像哪一級）、平均 log 機率、平均後悔（最佳手 log 機率
  扣實際手）、平均策略熵、平均最佳手 log 機率、手數 / 300。
  每盤分「目標玩家的手」與「對手的手」兩條序列（依手數 // 2 對齊），各過同一個 2 層 Transformer（加側別與位置嵌入）、
  注意力池化 + 平均池化，兩側串接後接全連接層，輸出 10 級。
  訓練資料：其他 4 折的驗證題棋局（約 9 萬盤，不含讓子數 2 以上的盤；這些盤的黑白標記與實際相反），標籤是目標玩家的等級。
  第 K 折的棋局與全部測試題由「不含第 K 折玩家」的模型預測：
    tgt = 以目標玩家為「自己」的 log 機率；opp = 兩側對調（以對手為「自己」）的 log 機率。
輸出格式與 server_katago_ft/kg_train_head.py 相同（val_fold{K}.npz、test_fold{K}.npz），再用
experiments/kg_head_2026-11-15/kg_to_heads.py 轉成題目層的 --heads 來源。

用法：
  python experiments/kg_seq_2026-11-17/kg_seq.py pilot                 # 訓練 fold 2、3、4，fold 1 監看，預測 fold 0，挑輪數
  python experiments/kg_seq_2026-11-17/kg_seq.py final --epochs 8      # 5 折正式，輸出到 --out
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from tools_no_throttle import no_throttle

no_throttle()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CACHE_DIR, RUNS_DIR, TEST_DIR
from src.data import read_questions

DENSE = RUNS_DIR / "katago" / "dense"
from src.config import DATA_ROOT  # noqa: E402
INDEX = DATA_ROOT / "server_bundle" / "index.npz"
L, NF, NC = 224, 9, 10
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def build(feat, tc):
    """feat：dense 特徵檔；tc：每盤目標玩家的執色。回傳 X (G, 2, L, 9) float16（0 目標側、1 對手側）、M (G, 2, L) bool。"""
    off = feat["offsets"]
    n = np.diff(off)
    G = len(n)
    gi = np.repeat(np.arange(G), n)
    turn = feat["turn"].astype(np.int64)
    logp = feat["logp"].astype(np.float32)
    top = feat["top"].astype(np.float32)
    ent = feat["ent"].astype(np.float32)
    side = (feat["color"].astype(np.int64) != tc[gi]).astype(np.int64)
    f = np.concatenate([logp - logp.mean(1, keepdims=True), np.clip(logp.mean(1, keepdims=True), -12, 0),
                        (top - logp).mean(1, keepdims=True), ent.mean(1, keepdims=True), top.mean(1, keepdims=True),
                        turn[:, None] / 300.0], 1)
    k = turn // 2
    if len(k) and k.max() >= L:
        raise SystemExit(f"有手數 {int(turn.max())} 超過支援的上限 {2 * L - 1}，請調大 L")
    X = np.zeros((G, 2, L, NF), np.float16)
    M = np.zeros((G, 2, L), bool)
    X[gi, side, k] = f
    M[gi, side, k] = True
    return X, M


class SeqNet(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NF, d), nn.GELU(), nn.Linear(d, d))
        self.side = nn.Embedding(2, d)
        self.pos = nn.Embedding(L, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.att = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(4 * d, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, NC))

    def pool(self, h, m):
        a = self.att(h).squeeze(-1).masked_fill(~m, -1e4).softmax(1)
        att = (a.unsqueeze(-1) * h).sum(1)
        mean = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([att, mean], -1)

    def forward(self, xs, ms, xo, mo):
        p = self.pos.weight
        hs = self.enc(self.inp(xs) + p + self.side.weight[0], src_key_padding_mask=~ms)
        ho = self.enc(self.inp(xo) + p + self.side.weight[1], src_key_padding_mask=~mo)
        return self.head(torch.cat([self.pool(hs, ms), self.pool(ho, mo)], -1))


def standardize(X, mu, sd):
    return ((X.float() - mu) / sd).to(torch.bfloat16 if DEV.type == "cuda" else torch.float32)


@torch.no_grad()
def predict(model, X, M, mu, sd, swap, bs=512):
    model.eval()
    out = []
    for a in range(0, len(X), bs):
        x = X[a:a + bs].to(DEV)
        m = M[a:a + bs].to(DEV)
        xs, xo = (x[:, 1], x[:, 0]) if swap else (x[:, 0], x[:, 1])
        ms, mo = (m[:, 1], m[:, 0]) if swap else (m[:, 0], m[:, 1])
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            z = model(standardize(xs, mu, sd), ms, standardize(xo, mu, sd), mo)
        out.append(F.log_softmax(z.float(), 1).cpu())
    return torch.cat(out).numpy()


def train(Xtr, Mtr, ytr, mu, sd, epochs, monitor=None, seed=0, bs=256, lr=1e-3, d=64):
    torch.manual_seed(seed)
    model = SeqNet(d=d).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(Xtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Xg, Mg, yg = Xtr.to(DEV), Mtr.to(DEV), torch.as_tensor(ytr).to(DEV)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xg), device=DEV)
        tot = n = 0
        for a in range(0, len(perm) - bs + 1, bs):
            b = perm[a:a + bs]
            x, m = Xg[b], Mg[b]
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                z = model(standardize(x[:, 0], mu, sd), m[:, 0], standardize(x[:, 1], mu, sd), m[:, 1])
            loss = F.cross_entropy(z.float(), yg[b], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
            n += len(b)
        msg = f"  輪 {ep + 1}/{epochs}：訓練損失 {tot / n:.4f}"
        if monitor is not None:
            lp = predict(model, monitor[0], monitor[1], mu, sd, swap=False)
            yy = monitor[2]
            msg += f"；監看折 NLL {-lp[np.arange(len(yy)), yy].mean():.4f}、逐盤準確率 {(lp.argmax(1) == yy).mean():.4f}"
        log(msg)
    return model


def load_fold(k, idx, hd):
    f = np.load(DENSE / f"fold{k}_val_s5_m01234.npz", allow_pickle=True)
    gid = f["keys"].astype(np.int64)
    if not (idx["fold"][gid] == k).all():  # 防止放錯檔案造成玩家洩漏
        raise SystemExit(f"fold{k}_val_s5_m01234.npz 內有不屬於第 {k} 折玩家的棋局")
    X, M = build(f, idx["color"][gid].astype(np.int64))
    return dict(gid=gid, X=torch.from_numpy(X), M=torch.from_numpy(M), y=idx["rank_id"][gid].astype(np.int64),
                ok=hd[gid] <= 1, n=M.sum(2))


def load_test():
    f = np.load(DENSE / "test_s5_m01234.npz", allow_pickle=True)
    keys = f["keys"].astype(str)
    _, games = read_questions([str(TEST_DIR / "rank_prediction_test_public.csv"), str(TEST_DIR / "rank_prediction_test_private.csv")])
    col = {(str(q), int(g)): int(c) for q, g, c in zip(games.question_id, games.game_index, games.color)}
    tc = np.array([col[(x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1]))] for x in keys], np.int64)
    X, M = build(f, tc)
    return dict(keys=keys, X=torch.from_numpy(X), M=torch.from_numpy(M), n=M.sum(2))


def cat(parts, key):
    return torch.cat([p[key] for p in parts]) if torch.is_tensor(parts[0][key]) else np.concatenate([p[key] for p in parts])


def scale(parts):
    X, M = cat(parts, "X"), cat(parts, "M")
    sub = torch.randperm(len(X))[:4000]
    v = X[sub][M[sub]].float()
    return v.mean(0).to(DEV), v.std(0).clamp(min=1e-3).to(DEV)


def game_metrics(lp, y):
    e = np.exp(lp) @ np.arange(NC)
    pred = lp.argmax(1)
    return (f"NLL {-lp[np.arange(len(y)), y].mean():.4f}、準確率 {(pred == y).mean():.4f}、差一級內 {(np.abs(pred - y) <= 1).mean():.4f}、"
            f"期望等級與真實的相關 {np.corrcoef(e, y)[0, 1]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilot", "final"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RUNS_DIR / "kg_seq" / "head"))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    idx = np.load(INDEX)
    hd = np.load(CACHE_DIR / "hd_v11.npy")
    folds = {k: load_fold(k, idx, hd) for k in range(5)}
    log("五折棋局序列建好：" + "、".join(f"fold {k} {len(folds[k]['gid']):,} 盤" for k in range(5)))

    if args.mode == "pilot":
        tr = [folds[k] for k in (2, 3, 4)]
        mon, te = folds[1], folds[0]
        keep = lambda p: p["ok"]
        Xtr, Mtr, ytr = (cat(tr, "X")[np.concatenate([p["ok"] for p in tr])], cat(tr, "M")[np.concatenate([p["ok"] for p in tr])],
                         cat(tr, "y")[np.concatenate([p["ok"] for p in tr])])
        mu, sd = scale(tr)
        log(f"pilot：訓練 {len(Xtr):,} 盤（fold 2、3、4），監看 fold 1，預測 fold 0；{args.epochs} 輪")
        mm = mon["ok"]
        model = train(Xtr, Mtr, ytr, mu, sd, args.epochs, monitor=(mon["X"][mm], mon["M"][mm], mon["y"][mm]), seed=args.seed, d=args.d)
        ok = te["ok"]
        lp = predict(model, te["X"][ok], te["M"][ok], mu, sd, swap=False)
        log("fold 0（留出，只含互先與讓先盤）逐盤：" + game_metrics(lp, te["y"][ok]))
        return

    test = load_test()
    log(f"測試題 {len(test['keys']):,} 盤")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in args.folds:
        if (out / f"test_fold{k}.npz").exists():
            log(f"fold {k} 已完成，跳過")
            continue
        tr = [folds[j] for j in range(5) if j != k]
        okm = np.concatenate([p["ok"] for p in tr])
        Xtr, Mtr, ytr = cat(tr, "X")[okm], cat(tr, "M")[okm], cat(tr, "y")[okm]
        mu, sd = scale(tr)
        log(f"fold {k}：訓練 {len(Xtr):,} 盤，{args.epochs} 輪")
        model = train(Xtr, Mtr, ytr, mu, sd, args.epochs, seed=args.seed + k, d=args.d)
        v = folds[k]
        tgt, opp = predict(model, v["X"], v["M"], mu, sd, swap=False), predict(model, v["X"], v["M"], mu, sd, swap=True)
        log(f"fold {k} 留出：" + game_metrics(tgt[v["ok"]], v["y"][v["ok"]]))
        np.savez(out / f"val_fold{k}.npz", keys=v["gid"], tgt=tgt.astype(np.float32), opp=opp.astype(np.float32),
                 n_tgt=v["n"][:, 0].astype(np.int32), n_opp=v["n"][:, 1].astype(np.int32))
        tt, to = predict(model, test["X"], test["M"], mu, sd, swap=False), predict(model, test["X"], test["M"], mu, sd, swap=True)
        np.savez(out / f"test_fold{k}.tmp.npz", keys=test["keys"], tgt=tt.astype(np.float32), opp=to.astype(np.float32))
        (out / f"test_fold{k}.tmp.npz").replace(out / f"test_fold{k}.npz")
        log(f"fold {k} 完成")
    log("全部完成")


if __name__ == "__main__":
    main()
