# -*- coding: utf-8 -*-
"""以題目為單位的序列模型（bag 模型）：每盤用 kg_seq 的 2 層 Transformer 編碼（讀 KataGo 4 個棋力設定的逐手機率），
同一題的所有盤再經過「盤層注意力 + 平均」池化，直接預測這位玩家的等級。

和 kg_seq.py 的差別：kg_seq 每盤各自預測、題目層再用手工統計彙整；這裡把「各盤怎麼合併」也一起學。
訓練資料（第 K 折）：其他 4 折驗證題用到的棋局（互先與讓先盤，讓子數 2 以上的盤黑白標記相反，丟掉）。
  袋子 = 該折的真實題目（盤集合）+ 隨機袋子（同玩家同執色的棋局池中隨機抽 5、10、15 或 20 盤，不放回，不足就全取）。
  損失 = 袋子交叉熵 + 0.3 × 每盤各自的交叉熵（輔助，穩定編碼器）。
第 K 折的 2,000 題與全部測試題由不含第 K 折玩家的模型預測：tgt = 以目標玩家為「自己」；opp = 兩側對調。
輸出 val_fold{K}.npz（question_id、tgt、opp：每題 10 級 log 機率）與 test_fold{K}.npz。

用法：
  python experiments/kg_seq_2026-11-17/kg_bag.py final --folds 0 --epochs 6 --out <GO_DATA_ROOT>/runs/kg_bag/pilot
  python experiments/kg_seq_2026-11-17/kg_bag.py final --epochs 6 --out <GO_DATA_ROOT>/runs/kg_bag/d64
"""
import argparse
import collections
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiments" / "kg_seq_2026-11-17"))
sys.path.insert(0, str(HERE))
EXP = PROJECT / "experiments"
SIDE_DROP = 0.2
SD = 15 # 側向量維度：對手等級直方圖 10（歸一）、前 10 名總質量、信心 c、讓子旗標、目標執色、缺失旗標

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import kg_seq as ks  # 重用資料建構（匯入時已呼叫 no_throttle）
from src.config import CACHE_DIR, RUNS_DIR, TEST_DIR
from src.data import read_questions

DEV, NC, MAXG = ks.DEV, ks.NC, 20
log = ks.log


class BagNet(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, drop=0.1, e=128, coords=False):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(ks.NF, d), nn.GELU(), nn.Linear(d, d))
        self.coords = coords
        if coords:  # 落子座標：整點嵌入 + 行嵌入 + 列嵌入（361 虛手、362 填充）
            self.c_pt = nn.Embedding(363, d)
            self.c_r = nn.Embedding(20, d)
            self.c_c = nn.Embedding(20, d)
        self.side = nn.Embedding(2, d)
        self.pos = nn.Embedding(ks.L, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.att = nn.Linear(d, 1)
        self.proj = nn.Sequential(nn.Linear(4 * d, e), nn.GELU(), nn.Dropout(drop))
        self.game_head = nn.Linear(e, NC)
        self.gate = nn.Linear(e, 1)
        self.bag_head = nn.Sequential(nn.Linear(2 * e + 1, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, NC))
        self.side_mlp = nn.Sequential(nn.Linear(SD, 64), nn.GELU(), nn.Linear(64, e))  # 對手 / 讓子 / 執色側向量 -> 盤嵌入

    def pool(self, h, m):
        a = self.att(h).squeeze(-1).masked_fill(~m, -1e4).softmax(1)
        att = (a.unsqueeze(-1) * h).sum(1)
        mean = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([att, mean], -1)

    def cemb(self, c):
        c = c.long()
        pt = c.clamp(max=362)
        row = torch.where(c < 361, c // 19, torch.full_like(c, 19))
        col = torch.where(c < 361, c % 19, torch.full_like(c, 19))
        return self.c_pt(pt) + self.c_r(row) + self.c_c(col)

    def encode(self, xs, ms, xo, mo, cs=None, co=None, sv=None):
        p = self.pos.weight
        es = self.cemb(cs) if (self.coords and cs is not None) else 0
        eo = self.cemb(co) if (self.coords and co is not None) else 0
        hs = self.enc(self.inp(xs) + p + self.side.weight[0] + es, src_key_padding_mask=~ms)
        ho = self.enc(self.inp(xo) + p + self.side.weight[1] + eo, src_key_padding_mask=~mo)
        e = self.proj(torch.cat([self.pool(hs, ms), self.pool(ho, mo)], -1))
        return e + self.side_mlp(sv.to(e.dtype)) if sv is not None else e

    def bag(self, e, valid):
        """e: (B, MAXG, E)；valid: (B, MAXG) bool。"""
        a = self.gate(e).squeeze(-1).masked_fill(~valid, -1e4).softmax(1)
        att = (a.unsqueeze(-1) * e).sum(1)
        mean = (e * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        n = torch.log(valid.sum(1, keepdim=True).float().clamp(min=1)) / 3.0
        return self.bag_head(torch.cat([att, mean, n], -1))


M3D = EXP / "next_ideas_2026-11-23" / "matcher_m3" / "data"
VS = None  # (1_000_000, SD) float32：訓練 / 驗證棋局（全域 gid）的側向量


def side_vec(prof_rank, idx, P, c, hd1, color):
    """idx/P: (n, 10) 配對器前 10 名候選的輪廓列號與後驗機率；回傳 (n, SD)。缺失旗標 = 0（有對手資訊）。"""
    n = len(idx)
    hist = np.zeros((n, 10), np.float32)
    ok = idx >= 0
    rk = np.where(ok, prof_rank[np.clip(idx, 0, None)], 0)
    for j in range(idx.shape[1]):
        np.add.at(hist, (np.arange(n), rk[:, j]), np.where(ok[:, j], P[:, j], 0.0))
    mass = hist.sum(1, keepdims=True)
    v = np.concatenate([hist / np.maximum(mass, 1e-9), mass, c[:, None], hd1[:, None], color[:, None], np.zeros((n, 1))], 1)
    return v.astype(np.float32)


def build_val_side(idx_np, hd):
    """驗證棋局的側向量，並做洩漏檢查：任何一盤的前 10 名候選都不得是目標玩家自己的輪廓（任一執色）。"""
    global VS
    ms = pd.read_pickle(EXP / "next_ideas_2026-11-21" / "opp_match" / "data" / "meta_sets.pkl")
    tabs = pd.read_pickle(EXP / "train_overlap_2026-11-17" / "data" / "tables.pkl")
    prof, vq = tabs["prof"], tabs["val"]
    z = np.load(M3D / "m3_lr2_VOPP.npz")
    gid, qi = ms["vg_gid"].astype(np.int64), ms["vg_q"].astype(np.int64)
    pid_t = vq.player_id.values[qi]
    cand_pid = np.where(z["idx"] >= 0, prof.player_id.values[np.clip(z["idx"], 0, None)], "")
    n_leak = int((cand_pid == pid_t[:, None]).sum())
    log(f"洩漏檢查：{len(gid):,} 盤 x 前 10 名候選中，含目標玩家自己輪廓的有 {n_leak} 個")
    assert n_leak == 0, "訓練 / 驗證棋局的對手向量含目標玩家自己的輪廓"
    assert (vq.color.values[qi] == idx_np["color"][gid]).all()
    v = side_vec(prof.rank_id.values.astype(np.int64), z["idx"], z["P"], z["c"].astype(np.float32),
                 (hd[gid] == 1).astype(np.float32), idx_np["color"][gid].astype(np.float32))
    VS = np.zeros((len(idx_np["color"]), SD), np.float32)
    VS[:, -1] = 1.0  # 預設缺失
    seen = np.zeros(len(VS), bool)
    for i, g in enumerate(gid):
        if not seen[g]:
            VS[g] = v[i]
            seen[g] = True
    log(f"側向量：覆蓋 {int(seen.sum()):,} 盤；平均前 10 名質量 {v[:, 10].mean():.3f}，平均信心 {v[:, 11].mean():.3f}")
    return prof


def build_test_side(test, prof, tg):
    """測試棋局（依 test['keys'] 順序）的側向量。"""
    ms = pd.read_pickle(EXP / "next_ideas_2026-11-21" / "opp_match" / "data" / "meta_sets.pkl")
    from src.go import sgf_handicap
    z = np.load(M3D / "m3_lr2_TOPP.npz")
    row = {(str(q), int(g)): i for i, (q, g) in enumerate(zip(tg.question_id.values, tg.game_index.values))}
    r = np.array([row[(x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1]))] for x in test["keys"]], np.int64)
    hdt = np.array([sgf_handicap(s) for s in tg.sgf.values], np.int64)
    tct = ms["tct"].astype(np.int64)
    v = side_vec(prof.rank_id.values.astype(np.int64), z["idx"][r], z["P"][r], z["c"][r].astype(np.float32),
                 (hdt[r] == 1).astype(np.float32), tct[r].astype(np.float32))
    log(f"測試側向量：{len(r):,} 盤；平均前 10 名質量 {v[:, 10].mean():.3f}，平均信心 {v[:, 11].mean():.3f}")
    return torch.from_numpy(v)


def load_questions(k):
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{k}_questions.pkl")
    return q.reset_index(drop=True)


def standardize(X, mu, sd):
    return ((X.float() - mu) / sd).to(torch.bfloat16 if DEV.type == "cuda" else torch.float32)


def soft_ce(z, y, eps):
    t = torch.zeros_like(z)
    t.scatter_add_(1, y[:, None], torch.ones_like(y, dtype=z.dtype)[:, None])
    lo, hi = (y - 1).clamp(min=0), (y + 1).clamp(max=NC - 1)
    t = t * (1 - 2 * eps)
    t.scatter_add_(1, lo[:, None], torch.full_like(y, eps, dtype=z.dtype)[:, None])
    t.scatter_add_(1, hi[:, None], torch.full_like(y, eps, dtype=z.dtype)[:, None])
    return -(t * F.log_softmax(z, 1)).sum(1).mean()


def make_bags(rng, fold_data, n_random, mix=0.0):
    """回傳 list of (game 全域列號 array, rank_id)。fold_data[j] 內含 ok、row（gid → 該折內列號）、questions、pools。
    mix > 0：隨機袋子中有這個比例改成「跨玩家同等級」袋子（每盤從該等級的隨機一個池抽一盤，標籤是等級）。"""
    bags = []
    for j, fd in fold_data.items():
        for gl, y in fd["real"]:
            bags.append((gl + fd["base"], y))
    keys = list(fold_data.keys())
    allpools = [(j, p) for j in keys for p in fold_data[j]["pools"]]
    n_mix = int(round(n_random * mix))
    n_same = n_random - n_mix
    pick = rng.integers(0, len(allpools), n_same)
    ns = rng.choice([5, 10, 15, 20], n_same)
    for pi, n in zip(pick, ns):
        j, (gl, y) = allpools[pi]
        sel = gl if len(gl) <= n else rng.choice(gl, n, replace=False)
        bags.append((sel + fold_data[j]["base"], y))
    if n_mix:
        by_rank = collections.defaultdict(list)
        for j, (gl, y) in allpools:
            by_rank[y].append((j, gl))
        ranks = sorted(by_rank)
        for n in rng.choice([5, 10, 15, 20], n_mix):
            y = ranks[int(rng.integers(0, len(ranks)))]
            cand = by_rank[y]
            rows = set()
            for pi in rng.integers(0, len(cand), n):
                j, gl = cand[int(pi)]
                rows.add(int(gl[int(rng.integers(0, len(gl)))]) + fold_data[j]["base"])
            bags.append((np.array(sorted(rows), np.int64), y))
    return bags


def prep_fold(k, idx, hd, use_coords=False, sub=1, use_mf=False):
    """一折的資料：X、M（CPU tensor）、ok、真實袋子（盤的折內列號）、同玩家同執色的池。"""
    d = ks.load_fold(k, idx, hd)
    d["S"] = torch.from_numpy(VS[d["gid"]])
    if use_mf:  # 手工棋形特徵接在 9 個 KataGo 特徵後面
        import pickle
        import kg_movefeat
        sgf = pickle.load(open(RUNS_DIR / "kg_bag" / "val_sgf_all.pkl", "rb"))
        f = np.load(ks.DENSE / f"fold{k}_val_s5_m01234.npz", allow_pickle=True)
        mf = kg_movefeat.fold_mf(k, f, idx["color"][d["gid"]].astype(np.int64), sgf)
        d["X"] = torch.cat([d["X"], torch.from_numpy(mf)], -1)
    if sub > 1:  # 只留手數 % sub == 0 的局面（特徵 8 是手數 / 300）；用來評估「每 sub 手取一個局面」的資料夠不夠
        turn = torch.round(d["X"][..., 8].float() * 300).long()
        d["M"] = d["M"] & (turn % sub == 0)
    if use_coords:
        import kg_coords
        f = np.load(ks.DENSE / f"fold{k}_val_s5_m01234.npz", allow_pickle=True)
        d["C"] = torch.from_numpy(kg_coords.fold_coords(k, f, idx["color"][d["gid"]].astype(np.int64)))
    q = load_questions(k)
    row = {int(g): i for i, g in enumerate(d["gid"])}
    ok = d["ok"]
    real, real_pid, pool = [], [], collections.defaultdict(set)
    for pid, gl, y in zip(q.player_id, q.gids, q.rank_id):
        loc = np.array([row[int(g)] for g in gl if ok[row[int(g)]]], np.int64)
        if len(loc):
            real.append((loc, int(y)))
            real_pid.append(pid)
        for g in gl:
            i = row[int(g)]
            if ok[i]:
                pool[(pid, int(idx["color"][int(g)]))].add(i)
    pools = [(np.array(sorted(s), np.int64), int(d["y"][next(iter(s))])) for s in pool.values()]
    pool_pid = [k[0] for k in pool.keys()]
    real_qid = [str(qq) for qq, gl in zip(q.question_id, q.gids) if any(ok[row[int(g)]] for g in gl)]
    return dict(d=d, q=q, row=row, real=real, real_qid=real_qid, real_pid=real_pid, pools=pools, pool_pid=pool_pid,
                pool_keys=list(pool.keys()), y=d["y"])


def add_extra(fp, ex):
    """把額外棋局（kg_extra.load_extra 的一折）接在該折資料後面：特徵、遮罩、標籤，並把它們加進同玩家同執色的池。"""
    d = fp["d"]
    n_q = len(d["X"])
    d["X"] = torch.cat([d["X"], ex["X"]])
    d["M"] = torch.cat([d["M"], ex["M"]])
    y_all = np.concatenate([np.asarray(d["y"]), ex["y"]])
    d["y"] = y_all
    fp["y"] = y_all
    pool = collections.defaultdict(set)
    for (pid, color), (gl, _) in zip(fp["pool_keys"], fp["pools"]):
        pool[(pid, color)] |= set(int(g) for g in gl)
    for i, (pid, color) in enumerate(zip(ex["pid"], ex["color"])):
        pool[(pid, int(color))].add(n_q + i)
    fp["pool_keys"] = list(pool.keys())
    fp["pools"] = [(np.array(sorted(v), np.int64), int(y_all[next(iter(v))])) for v in pool.values()]
    fp["pool_pid"] = [k[0] for k in pool.keys()]


def train(parts, epochs, seed, n_random, d, bpb=24, lr=1e-3, aux=0.3, use_coords=False, frac=1.0, soft=0.0, pseudo=None, swap_p=0.0, mdrop=0.0, drop=0.1, wd=0.01, mix=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # 把訓練折接成一個大 tensor，袋子用全域列號
    fold_data, Xs, Ms, ys, base = {}, [], [], [], 0
    keep = None
    if frac < 1.0:  # 學習曲線：只留一部分玩家的題目與棋局池（依種子固定）
        allp = sorted(set(pp for p in parts.values() for pp in p["real_pid"] + p["pool_pid"]))
        keep = set(np.random.default_rng(12345 + seed).permutation(allp)[:int(len(allp) * frac)])
    for j, p in parts.items():
        real, pools = p["real"], p["pools"]
        if keep is not None:
            real = [r for r, pp in zip(real, p["real_pid"]) if pp in keep]
            pools = [r for r, pp in zip(pools, p["pool_pid"]) if pp in keep]
        fold_data[j] = dict(real=real, pools=pools, base=base)
        Xs.append(p["d"]["X"]), Ms.append(p["d"]["M"]), ys.append(torch.as_tensor(p["y"]))
        base += len(p["d"]["X"])
    n_lab = base
    pseudo_bags = []
    if pseudo is not None:  # pseudo = (fold_part, {question_id: 10 維機率})：該折自己的題目（無標籤）當軟標籤袋子
        pp, soft_map = pseudo
        Xs.append(pp["d"]["X"]), Ms.append(pp["d"]["M"]), ys.append(torch.zeros(len(pp["d"]["X"]), dtype=torch.long))
        for (loc, _), qid in zip(pp["real"], pp["real_qid"]):
            pseudo_bags.append((loc + base, np.asarray(soft_map[qid], np.float32)))
        base += len(pp["d"]["X"])
    Xg, Mg, yg = torch.cat(Xs).to(DEV), torch.cat(Ms).to(DEV), torch.cat(ys).to(DEV)
    Sg = torch.cat([p["d"]["S"] for p in parts.values()]).to(DEV)
    Cg = torch.cat([p["d"]["C"] for p in parts.values()]).to(DEV) if use_coords else None  # 座標與偽標籤不同時使用
    sub = torch.randperm(len(Xg))[:4000]
    v = Xg[sub][Mg[sub]].float()
    mu, sd = v.mean(0), v.std(0).clamp(min=1e-3)
    model = BagNet(d=d, coords=use_coords, drop=drop).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_bags = sum(len(fd["real"]) for fd in fold_data.values()) + n_random + len(pseudo_bags)
    steps = epochs * (n_bags // bpb)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for ep in range(epochs):
        model.train()
        bags = make_bags(rng, fold_data, n_random, mix) + pseudo_bags
        order = rng.permutation(len(bags))
        tot = tot_b = n = 0
        for a in range(0, len(order) - bpb + 1, bpb):
            chunk = [bags[i] for i in order[a:a + bpb]]
            rows = np.concatenate([b[0] for b in chunk])
            lens = np.array([len(b[0]) for b in chunk])
            T = np.zeros((len(chunk), NC), np.float32)
            for i, b in enumerate(chunk):
                if isinstance(b[1], np.ndarray):
                    T[i] = b[1]
                else:
                    T[i] = 0.05 / NC
                    T[i, b[1]] += 0.95
            Tt = torch.as_tensor(T, device=DEV)
            ridx = torch.as_tensor(rows, device=DEV)
            x, m = Xg[ridx], Mg[ridx]
            if mdrop > 0:  # 隨機丟掉一部分局面（序列層級的資料增強）；至少留 1 個
                keepm = (torch.rand(m.shape, device=DEV) > mdrop) & m
                m = torch.where(keepm.any(-1, keepdim=True), keepm, m)
            if swap_p > 0 and rng.random() < swap_p:  # 兩側對調（假設對手與目標玩家棋力相近）：同樣的標籤
                x, m = x.flip(1), m.flip(1)
            cc = Cg[ridx] if use_coords else None
            sv = Sg[ridx].clone()
            dropm = torch.rand(len(sv), device=DEV) < SIDE_DROP  # 20% 盤的對手向量換成缺失符號（保留讓子旗標與執色）
            sv[dropm, :12] = 0
            sv[dropm, 14] = 1
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                e = model.encode(standardize(x[:, 0], mu, sd), m[:, 0], standardize(x[:, 1], mu, sd), m[:, 1],
                                 cc[:, 0] if use_coords else None, cc[:, 1] if use_coords else None, sv).float()
                pad = torch.zeros(len(chunk), MAXG, e.shape[1], device=DEV)
                valid = torch.zeros(len(chunk), MAXG, dtype=torch.bool, device=DEV)
                off = 0
                for i, L in enumerate(lens):
                    pad[i, :L] = e[off:off + L]
                    valid[i, :L] = True
                    off += L
                zb = model.bag(pad, valid)
                zg = model.game_head(e)
            loss_b = -(Tt * F.log_softmax(zb.float(), 1)).sum(1).mean()
            lab = (ridx < n_lab).float()  # 偽標籤折的盤沒有逐盤標籤，輔助損失只用標記折
            if soft > 0:
                loss_g = soft_ce(zg.float(), yg[ridx], soft)
            else:
                lg_ = F.cross_entropy(zg.float(), yg[ridx], label_smoothing=0.05, reduction="none")
                loss_g = (lg_ * lab).sum() / lab.sum().clamp(min=1)
            loss = loss_b + aux * loss_g
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(chunk)
            tot_b += loss_b.item() * len(chunk)
            n += len(chunk)
        log(f"  輪 {ep + 1}/{epochs}：袋子數 {len(bags):,}，總損失 {tot / n:.4f}（袋子 {tot_b / n:.4f}）")
    return model, mu, sd


@torch.no_grad()
def predict_bags(model, X, M, mu, sd, bags, swap, bs=24, Cc=None, S=None):
    """bags：list of 列號 array（可為空 → 回傳均勻機率）。回傳 (len(bags), 10) log 機率。"""
    model.eval()
    out = []
    for a in range(0, len(bags), bs):
        chunk = bags[a:a + bs]
        lens = np.array([len(b) for b in chunk])
        rows = np.concatenate([b for b in chunk if len(b)] or [np.zeros(0, np.int64)])
        if len(rows) == 0:
            out.append(torch.full((len(chunk), NC), -math.log(NC)))
            continue
        x = X[torch.as_tensor(rows)].to(DEV)
        m = M[torch.as_tensor(rows)].to(DEV)
        xs, xo = (x[:, 1], x[:, 0]) if swap else (x[:, 0], x[:, 1])
        ms, mo = (m[:, 1], m[:, 0]) if swap else (m[:, 0], m[:, 1])
        cs = co = None
        if Cc is not None:
            c = Cc[torch.as_tensor(rows)].to(DEV)
            cs, co = (c[:, 1], c[:, 0]) if swap else (c[:, 0], c[:, 1])
        sv = S[torch.as_tensor(rows)].to(DEV).clone()
        if swap:  # 對調側的對手向量沒有意義：換成缺失符號（opp 輸出本專家不使用）
            sv[:, :12] = 0
            sv[:, 14] = 1
            sv[:, 13] = 1 - sv[:, 13]
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            e = model.encode(standardize(xs, mu, sd), ms, standardize(xo, mu, sd), mo, cs, co, sv).float()
            pad = torch.zeros(len(chunk), MAXG, e.shape[1], device=DEV)
            valid = torch.zeros(len(chunk), MAXG, dtype=torch.bool, device=DEV)
            off = 0
            for i, L in enumerate(lens):
                pad[i, :L] = e[off:off + L]
                valid[i, :L] = True
                off += L
            z = model.bag(pad, valid)
        lp = F.log_softmax(z.float(), 1).cpu()
        for i, L in enumerate(lens):
            if L == 0:
                lp[i] = -math.log(NC)
        out.append(lp)
    return torch.cat(out).numpy()


def test_bags():
    """測試題：回傳 (question_ids, 每題的盤列號 list, test dict)。"""
    test = ks.load_test()
    qid = [x.rsplit("_", 1)[0] for x in test["keys"]]
    rows = collections.defaultdict(list)
    for i, qq in enumerate(qid):
        rows[qq].append(i)
    qids = sorted(rows)
    return qids, [np.array(rows[x], np.int64) for x in qids], test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["final"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-bags", type=int, default=8000)
    ap.add_argument("--coords", action="store_true", help="加入每手的落子座標嵌入")
    ap.add_argument("--frac", type=float, default=1.0, help="訓練玩家比例（學習曲線用）")
    ap.add_argument("--soft", type=float, default=0.0, help="序數軟標籤的鄰級質量（0 = 不用）")
    ap.add_argument("--sub", type=int, default=1, help="只用手數 %% sub == 0 的局面")
    ap.add_argument("--pseudo", default="", help="偽標籤檔（npz：question_id、P）；第 K 折訓練時把第 K 折自己的題目當軟標籤袋子")
    ap.add_argument("--swap", type=float, default=0.0, help="訓練時兩側對調的機率")
    ap.add_argument("--mf", action="store_true", help="加入每手的手工棋形特徵（8 維）")
    ap.add_argument("--mdrop", type=float, default=0.0, help="訓練時隨機丟掉的局面比例")
    ap.add_argument("--drop", type=float, default=0.1, help="模型 dropout")
    ap.add_argument("--wd", type=float, default=0.01, help="權重衰減")
    ap.add_argument("--extra", nargs="*", default=[], help="額外訓練棋局的分片資料夾（kg_prof_extract.py 的輸出，可多個）")
    ap.add_argument("--extra-max", type=int, default=0, help="每折最多用幾盤額外棋局（0 不限；學習曲線用）")
    ap.add_argument("--mix", type=float, default=0.0, help="隨機袋子中改成跨玩家同等級袋子的比例")
    ap.add_argument("--full", action="store_true", help="用五折全部的驗證題與盤池訓練一個模型（不留驗證折），只輸出測試題機率 test_full.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    idx = np.load(ks.INDEX)
    hd = np.load(CACHE_DIR / "hd_v11.npy")
    prof = build_val_side(dict(color=np.asarray(idx["color"])), hd)
    folds = {k: prep_fold(k, idx, hd, args.coords, args.sub, args.mf) for k in range(5)}
    log("五折袋子準備好：" + "、".join(f"fold {k} 真實 {len(folds[k]['real']):,} 袋、池 {len(folds[k]['pools'])} 個" for k in range(5)))
    tq, tb, test = test_bags()
    _, tg = read_questions([str(TEST_DIR / "rank_prediction_test_public.csv"), str(TEST_DIR / "rank_prediction_test_private.csv")])
    test["S"] = build_test_side(test, prof, tg)
    if args.mf:
        import kg_movefeat
        f = np.load(ks.DENSE / "test_s5_m01234.npz", allow_pickle=True)
        keys = f["keys"].astype(str)
        _, games = read_questions([str(TEST_DIR / "rank_prediction_test_public.csv"), str(TEST_DIR / "rank_prediction_test_private.csv")])
        col = {(str(q), int(g)): int(c) for q, g, c in zip(games.question_id, games.game_index, games.color)}
        tc = np.array([col[(x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1]))] for x in keys], np.int64)
        test["X"] = torch.cat([test["X"], torch.from_numpy(kg_movefeat.test_mf(f, tc))], -1)
    if args.sub > 1:
        test["M"] = test["M"] & (torch.round(test["X"][..., 8].float() * 300).long() % args.sub == 0)
    if args.coords:
        import kg_coords
        f = np.load(ks.DENSE / "test_s5_m01234.npz", allow_pickle=True)
        keys = f["keys"].astype(str)
        _, games = read_questions([str(TEST_DIR / "rank_prediction_test_public.csv"), str(TEST_DIR / "rank_prediction_test_private.csv")])
        col = {(str(q), int(g)): int(c) for q, g, c in zip(games.question_id, games.game_index, games.color)}
        tc = np.array([col[(x.rsplit("_", 1)[0], int(x.rsplit("_", 1)[1]))] for x in keys], np.int64)
        test["C"] = torch.from_numpy(kg_coords.test_coords(f, tc))
    log(f"測試題 {len(tq)} 題")
    if args.extra:
        import kg_extra
        ex = kg_extra.load_extra(args.extra, idx, args.extra_max)
        for j, e in ex.items():
            add_extra(folds[j], e)
        log("額外棋局：" + "、".join(f"fold {j} {len(e['gid']):,} 盤" for j, e in sorted(ex.items())))
    if args.mf:
        ks.NF = 9 + 8  # BagNet 的輸入維度（資料與測試題都建好之後才改，build 仍用 9）
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.full:
        if (out / "test_full.npz").exists():
            log("test_full 已完成，跳過")
            return
        parts = {j: folds[j] for j in range(5)}
        log(f"全量訓練：{sum(len(p['d']['gid']) for p in parts.values()):,} 盤，{args.epochs} 輪，種子 {args.seed}")
        model, mu, sd = train(parts, args.epochs, args.seed + 100, args.random_bags, args.d, use_coords=args.coords, frac=args.frac,
                              soft=args.soft, swap_p=args.swap, mdrop=args.mdrop, drop=args.drop, wd=args.wd, mix=args.mix)
        tt = predict_bags(model, test["X"], test["M"], mu, sd, tb, swap=False, Cc=test.get("C"), S=test["S"])
        to = predict_bags(model, test["X"], test["M"], mu, sd, tb, swap=True, Cc=test.get("C"), S=test["S"])
        np.savez(out / "test_full.tmp.npz", question_id=np.array(tq), tgt=tt.astype(np.float32), opp=to.astype(np.float32))
        (out / "test_full.tmp.npz").replace(out / "test_full.npz")
        log("全量訓練完成")
        return
    for k in args.folds:
        if (out / f"test_fold{k}.npz").exists():
            log(f"fold {k} 已完成，跳過")
            continue
        parts = {j: folds[j] for j in range(5) if j != k}
        log(f"fold {k}：訓練 {sum(len(p['d']['gid']) for p in parts.values()):,} 盤，{args.epochs} 輪")
        ps = None
        if args.pseudo:
            z = np.load(args.pseudo)
            ps = (folds[k], {str(q): pr for q, pr in zip(z["question_id"].astype(str), z["P"])})
        model, mu, sd = train(parts, args.epochs, args.seed + k, args.random_bags, args.d, use_coords=args.coords, frac=args.frac,
                              soft=args.soft, pseudo=ps, swap_p=args.swap,
                              mdrop=args.mdrop, drop=args.drop, wd=args.wd, mix=args.mix)
        v = folds[k]
        vb = []  # 每題的盤（去掉讓子數 2 以上的盤；全被去掉就用空袋子 = 均勻機率）
        for gl in v["q"].gids:
            vb.append(np.array([v["row"][int(g)] for g in gl if v["d"]["ok"][v["row"][int(g)]]], np.int64))
        vc = v["d"].get("C")
        tgt = predict_bags(model, v["d"]["X"], v["d"]["M"], mu, sd, vb, swap=False, Cc=vc, S=v["d"]["S"])
        opp = predict_bags(model, v["d"]["X"], v["d"]["M"], mu, sd, vb, swap=True, Cc=vc, S=v["d"]["S"])
        y = v["q"].rank_id.values
        pr = tgt.argmax(1)
        log(f"fold {k} 留出題目：NLL {-tgt[np.arange(len(y)), y].mean():.4f}、準確率 {(pr == y).mean():.4f}、差一級內 {(np.abs(pr - y) <= 1).mean():.4f}")
        np.savez(out / f"val_fold{k}.npz", question_id=v["q"].question_id.values.astype(str), tgt=tgt.astype(np.float32), opp=opp.astype(np.float32))
        tt = predict_bags(model, test["X"], test["M"], mu, sd, tb, swap=False, Cc=test.get("C"), S=test["S"])
        to = predict_bags(model, test["X"], test["M"], mu, sd, tb, swap=True, Cc=test.get("C"), S=test["S"])
        np.savez(out / f"test_fold{k}.tmp.npz", question_id=np.array(tq), tgt=tt.astype(np.float32), opp=to.astype(np.float32))
        (out / f"test_fold{k}.tmp.npz").replace(out / f"test_fold{k}.npz")
        log(f"fold {k} 完成")
    log("全部完成")


if __name__ == "__main__":
    main()
