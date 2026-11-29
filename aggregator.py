"""兩段式聚合模型：凍結逐手模型，學習「一題（同一玩家 5 到 20 盤）」的聚合方式。

extract：用凍結的逐手模型，對訓練折玩家（每位玩家每種執色最多 cap 盤）與驗證折題目的所有盤，
         存下每個目標手的 embedding（fp16）、逐手 log 機率與手數。
train  ：從訓練折玩家即時抽題（同一玩家、同一執色、5/10/15/20 盤，先均勻抽等級再均勻抽玩家），
         以題目為單位訓練聚合模型；保留 5% 訓練玩家的題目做早停。
eval   ：對驗證折題目輸出題目層級 logits，並用與 eval_questions.py 相同的方式（argmax、期望分數、
         依盤數校準的兩折交叉）評估。

模型：盤內「逐手 embedding + 手數位置」→（可選）Transformer → 注意力加權得到盤向量；
     盤間注意力加權得到題目向量 → MLP。輸出加上殘差項 a * S + b，S 為各盤各手 log 機率的平均
     （即現有的平均聚合），最後一層初始化為 0，所以訓練起點等於校準過的平均聚合。

用法：
  python aggregator.py extract --val-fold 0 --ckpt-path <GO_DATA_ROOT>\\runs\\move_v2\\fold0\\best_model.pth --blocks 10
  python aggregator.py train --val-fold 0 --arch tf
  python aggregator.py eval  --val-fold 0 --arch tf
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import NUM_CLASSES, QUESTION_SIZES, RUNS_DIR
from src.data import MoveEvalDataset, collate_moves, load_meta
from src.metric import GAIN, decide_argmax, decide_expected, summarize
from train_rank import DEVICE, fold_assignment

POS_BUCKET = 4      # 手數位置以每 4 手為一格
MAX_POS = 128


def agg_dir(fold, override=None):
    """聚合模型的資料夾；override（--work-dir）給實驗用，避免動到正式的 runs\agg\foldK。"""
    d = Path(override) if override else RUNS_DIR / "agg" / f"fold{fold}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def apply_d4(x, sym):
    """棋盤對稱：sym 為 0 到 7 時固定套用該種（順序同 train_rank.d4_views：旋轉 sym // 2 次，sym 為奇數時再左右翻轉），
    為 "random" 時每一手各自隨機（同 train_rank.random_d4），為 None 時不變。整手的所有平面一起轉換。"""
    if sym is None:
        return x
    if sym == "random":
        from train_rank import random_d4
        return random_d4(x)
    r = torch.rot90(x, sym // 2, dims=(2, 3))
    return torch.flip(r, dims=(3,)) if sym % 2 else r


# ---------------------------------------------------------------- extract

def target_positions(color, n_moves):
    """目標玩家下的手的手數（全部對局黑先、黑白交替）。"""
    return np.arange(color, n_moves, 2, dtype=np.uint16)


@torch.no_grad()
def extract_split(model, dataset, colors, n_moves, out_prefix, workers, sym=None):
    """dataset 為 MoveEvalDataset（快取或 SGF 字串皆可），順序需與 colors、n_moves 一致。
    sym 見 apply_d4（預設 None，與正式抽取相同）。"""
    counts = np.array([len(range(c, n, 2)) for c, n in zip(colors, n_moves)], dtype=np.int64)
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    emb_dim = model.fc.in_features
    emb = np.lib.format.open_memmap(f"{out_prefix}_emb.npy", mode="w+", dtype=np.float16, shape=(total, emb_dim))
    lp = np.lib.format.open_memmap(f"{out_prefix}_lp.npy", mode="w+", dtype=np.float16, shape=(total, NUM_CLASSES))
    pos = np.concatenate([target_positions(c, n) for c, n in zip(colors, n_moves)])
    np.save(f"{out_prefix}_pos.npy", pos)

    loader = DataLoader(dataset, batch_size=8, shuffle=False,
                        num_workers=workers, pin_memory=True, collate_fn=collate_moves)
    ptr = 0
    t0 = time.time()
    for bi, (x, owner) in enumerate(loader):
        for a in range(0, len(x), 1024):
            xb = apply_d4(x[a:a + 1024].to(DEVICE, non_blocking=True).float(), sym).contiguous(
                memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model.embed(xb)
                z = model.fc_2(F.relu(model.fc(e)))
            n = len(xb)
            emb[ptr:ptr + n] = e.float().cpu().numpy().astype(np.float16)
            lp[ptr:ptr + n] = F.log_softmax(z.float(), dim=1).cpu().numpy().astype(np.float16)
            ptr += n
        if bi % 2000 == 0:
            print(f"  {out_prefix.name}: {ptr:,}/{total:,} 手，{(time.time() - t0) / 60:.1f} 分", flush=True)
    assert ptr == total, f"寫入 {ptr} 手，預期 {total}"
    emb.flush()
    lp.flush()
    return offsets


def cmd_extract(args):
    from train_move import make_model
    out = agg_dir(args.val_fold)
    meta = load_meta()
    fold = fold_assignment(meta)
    model = make_model(args)
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cpu"))
    model.eval()

    if args.opponent:
        # 沿用已抽取的同一批盤，改以對手為視角抽對手下的手
        mi = meta.set_index("gid")
        for split in ("train", "val"):
            m = np.load(out / f"{split}_meta.npz")
            gids = m["gids"]
            colors = 1 - mi.loc[gids, "color"].values
            n_moves = mi.loc[gids, "n_moves"].values
            print(f"{split} 對手視角抽取 {len(gids):,} 盤", flush=True)
            off = extract_split(model, MoveEvalDataset(colors, gids=gids), colors, n_moves,
                                out / f"{split}_opp", args.workers)
            np.savez(out / f"{split}_opp_meta.npz", gids=gids, offsets=off)
        print("對手視角抽取完成", flush=True)
        return

    # 訓練折：每位玩家每種執色最多 cap 盤
    tr = meta[fold != args.val_fold]
    tr = tr.sample(frac=1.0, random_state=args.seed).groupby(["player_id", "color"]).head(args.cap)
    tr = tr.sort_values("gid")
    print(f"訓練折抽取 {len(tr):,} 盤（{tr.player_id.nunique():,} 位玩家）", flush=True)
    off = extract_split(model, MoveEvalDataset(tr.color.values, gids=tr.gid.values), tr.color.values,
                        tr.n_moves.values, out / "train", args.workers)
    np.savez(out / "train_meta.npz", gids=tr.gid.values, offsets=off, rank_id=tr.rank_id.values,
             color=tr.color.values, player=tr.player_id.values.astype(str))

    # 驗證折題目用到的盤
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    vg = np.unique(np.concatenate(q.gids.values))
    vm = meta.set_index("gid").loc[vg]
    off = extract_split(model, MoveEvalDataset(vm.color.values, gids=vg), vm.color.values,
                        vm.n_moves.values, out / "val", args.workers)
    np.savez(out / "val_meta.npz", gids=vg, offsets=off, rank_id=vm.rank_id.values, color=vm.color.values)
    print("抽取完成", flush=True)


# ---------------------------------------------------------------- data

class _Part:
    def __init__(self, prefix):
        self.emb = np.load(f"{prefix}_emb.npy", mmap_mode="r")
        self.lp = np.load(f"{prefix}_lp.npy", mmap_mode="r")
        self.pos = np.load(f"{prefix}_pos.npy", mmap_mode="r")
        m = np.load(f"{prefix}_meta.npz")
        self.gids, self.offsets = m["gids"], m["offsets"]
        self.meta = {k: m[k] for k in m.files}

    def take(self, row, max_moves, rng):
        a, b = self.offsets[row], self.offsets[row + 1]
        idx = np.arange(a, b)
        if max_moves and len(idx) > max_moves:
            idx = np.sort(rng.choice(idx, size=max_moves, replace=False))
        return self.emb[idx], self.lp[idx], np.minimum(self.pos[idx] // POS_BUCKET, MAX_POS - 1)


class EmbStore:
    """目標玩家的逐手資料；給 opp_prefix 時另外串接對手的逐手資料（side = 1）。"""

    def __init__(self, prefix, opp_prefix=None):
        self.main = _Part(prefix)
        self.opp = _Part(opp_prefix) if opp_prefix else None
        if self.opp is not None:
            assert np.array_equal(self.opp.gids, self.main.gids), "對手資料與目標資料的盤序不同"
        self.emb = self.main.emb
        self.gids, self.offsets, self.meta = self.main.gids, self.main.offsets, self.main.meta
        self.row_of = {g: i for i, g in enumerate(self.gids.tolist())}

    def game(self, row, max_moves, rng):
        e, l, p = self.main.take(row, max_moves, rng)
        side = np.zeros(len(e), np.int64)
        if self.opp is not None:
            e2, l2, p2 = self.opp.take(row, max_moves, rng)
            e, l, p = np.concatenate([e, e2]), np.concatenate([l, l2]), np.concatenate([p, p2])
            side = np.concatenate([side, np.ones(len(e2), np.int64)])
        return e, l, p, side


def make_batch(store, questions, max_moves, rng):
    """questions：list of list of row。回傳補齊後的張量與遮罩。"""
    B = len(questions)
    G = max(len(q) for q in questions)
    games = [[store.game(r, max_moves, rng) for r in q] for q in questions]
    M = max(len(g[0]) for qg in games for g in qg)
    E = store.emb.shape[1]
    emb = np.zeros((B, G, M, E), np.float16)
    lp = np.zeros((B, G, M, NUM_CLASSES), np.float16)
    pos = np.zeros((B, G, M), np.int64)
    side = np.zeros((B, G, M), np.int64)
    mmask = np.zeros((B, G, M), bool)
    gmask = np.zeros((B, G), bool)
    for i, qg in enumerate(games):
        for j, (e, l, p, s) in enumerate(qg):
            n = len(e)
            emb[i, j, :n], lp[i, j, :n], pos[i, j, :n], side[i, j, :n] = e, l, p, s
            mmask[i, j, :n] = True
            gmask[i, j] = True
    t = lambda a: torch.from_numpy(a).to(DEVICE, non_blocking=True)
    return (t(emb).float(), t(lp).float(), t(pos), t(side), t(mmask), t(gmask))


class QuestionSampler:
    """先均勻抽等級，再均勻抽（玩家, 執色），再抽 N 盤（N 不超過該玩家該執色的盤數）。"""

    def __init__(self, store, players_keep):
        m = store.meta
        df = pd.DataFrame({"row": np.arange(len(m["gids"])), "rank": m["rank_id"], "color": m["color"],
                           "player": m["player"]})
        df = df[df.player.isin(players_keep)]
        g = df.groupby(["rank", "player", "color"])["row"].apply(np.array)
        g = g[g.apply(len) >= min(QUESTION_SIZES)]
        self.by_rank = {r: list(g.loc[r].values) for r in sorted(set(g.index.get_level_values(0)))}

    def sample(self, rng):
        r = int(rng.choice(list(self.by_rank)))
        rows = self.by_rank[r][rng.integers(len(self.by_rank[r]))]
        sizes = [n for n in QUESTION_SIZES if n <= len(rows)]
        n = int(rng.choice(sizes))
        return list(rng.choice(rows, size=n, replace=False)), r


# ---------------------------------------------------------------- model

class MoveSetAggregator(nn.Module):
    def __init__(self, emb_dim, d=128, layers=2, heads=4, use_tf=True, dropout=0.1, use_opp=False):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, d))
        self.lp_proj = nn.Linear(NUM_CLASSES, d)
        self.pos = nn.Embedding(MAX_POS, d)
        self.use_opp = use_opp
        if use_opp:
            self.side_emb = nn.Embedding(2, d)  # 0 目標玩家、1 對手
        self.use_tf = use_tf
        if use_tf:
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=dropout, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.move_attn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.game_attn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, NUM_CLASSES))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.res_scale = nn.Parameter(torch.tensor(1.0))
        self.res_bias = nn.Parameter(torch.zeros(NUM_CLASSES))

    def forward(self, emb, lp, pos, side, mmask, gmask):
        B, G, M, _ = emb.shape
        x = self.inp(emb) + self.lp_proj(lp) + self.pos(pos)
        if self.use_opp:
            x = x + self.side_emb(side)
        x = x.view(B * G, M, -1)
        mm = mmask.view(B * G, M).clone()
        mm[~mm.any(1), 0] = True  # 補齊用的空盤至少留一格，避免全遮罩
        if self.use_tf:
            x = self.tf(x, src_key_padding_mask=~mm)
        a = self.move_attn(x).squeeze(-1).masked_fill(~mm, float("-inf")).softmax(1)
        g = (a.unsqueeze(-1) * x).sum(1).view(B, G, -1)
        b = self.game_attn(g).squeeze(-1).masked_fill(~gmask, float("-inf")).softmax(1)
        q = (b.unsqueeze(-1) * g).sum(1)
        # 殘差：各盤各手 log 機率的平均（現有的平均聚合；有對手資料時為雙方所有手的平均）
        mmf = mmask.float().unsqueeze(-1)
        lp_game = (lp * mmf).sum(2) / mmf.sum(2).clamp(min=1)
        gf = gmask.float().unsqueeze(-1)
        S = (lp_game * gf).sum(1) / gf.sum(1)
        return self.head(q) + self.res_scale * S + self.res_bias


# ---------------------------------------------------------------- train / eval

def split_players(store, holdout, seed):
    players = np.unique(store.meta["player"])
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(players, size=int(len(players) * holdout), replace=False).tolist())
    return [p for p in players if p not in hold], list(hold)


@torch.no_grad()
def predict_questions(model, store, questions, max_moves, batch=8):
    model.eval()
    rng = np.random.default_rng(0)
    out = []
    for i in range(0, len(questions), batch):
        out.append(model(*make_batch(store, questions[i:i + batch], max_moves, rng)).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def tag(args):
    """檔名用的模型代號：架構 + 是否含對手的手 + 實驗後綴（--tag-suffix）。"""
    return args.arch + ("_opp" if args.opp else "") + getattr(args, "tag_suffix", "")


def build(args, emb_dim):
    return MoveSetAggregator(emb_dim, d=args.d, layers=args.layers, use_tf=args.arch == "tf",
                             use_opp=args.opp).to(DEVICE)


def score_of(logits, y):
    return float(GAIN[decide_expected(torch.softmax(torch.from_numpy(logits), 1).numpy()), y].mean())


def cmd_train(args):
    torch.manual_seed(args.seed)
    out = agg_dir(args.val_fold, getattr(args, "work_dir", None))
    store = EmbStore(out / "train", out / "train_opp" if args.opp else None)
    keep, hold = split_players(store, 0.05, args.seed)
    tr_sampler = QuestionSampler(store, keep)
    ho_sampler = QuestionSampler(store, hold)
    rng_h = np.random.default_rng(123)
    ho = [ho_sampler.sample(rng_h) for _ in range(args.holdout_questions)]
    ho_q, ho_y = [q for q, _ in ho], np.array([r for _, r in ho])
    print(f"訓練玩家 {len(keep):,}、早停玩家 {len(hold):,}（{len(ho)} 題）", flush=True)

    model = build(args, store.emb.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * args.steps
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    rng = np.random.default_rng(args.seed)
    base = predict_questions(model, store, ho_q, args.eval_moves)
    best = score_of(base, ho_y)
    print(f"初始（等於平均聚合）早停題分數 {best:.4f}", flush=True)
    torch.save(model.state_dict(), out / f"agg_{tag(args)}_best.pth")
    history = []
    for ep in range(args.epochs):
        t0 = time.time()
        loss_sum = 0.0
        for step in range(args.steps):
            batch = [tr_sampler.sample(rng) for _ in range(args.batch)]
            y = torch.tensor([r for _, r in batch], device=DEVICE)
            logits = model(*make_batch(store, [q for q, _ in batch], args.train_moves, rng))
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
        z = predict_questions(model, store, ho_q, args.eval_moves)
        s = score_of(z, ho_y)
        rec = {"epoch": ep + 1, "train_loss": loss_sum / args.steps, "holdout_score": s,
               "res_scale": float(model.res_scale), "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if s > best:
            best = s
            torch.save(model.state_dict(), out / f"agg_{tag(args)}_best.pth")
    pd.DataFrame(history).to_csv(out / f"agg_{tag(args)}_history.csv", index=False)
    print(f"完成，最佳早停題分數 {best:.4f}", flush=True)


def cmd_eval(args):
    from eval_questions import apply_calibration, fit_calibration
    out = agg_dir(args.val_fold)
    store = EmbStore(out / "val", out / "val_opp" if args.opp else None)
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    questions = [[store.row_of[g] for g in gids] for gids in q.gids.values]
    true, sizes = q.rank_id.values, q.num_games.values
    model = build(args, store.emb.shape[1])
    model.load_state_dict(torch.load(out / f"agg_{tag(args)}_best.pth", map_location="cpu"))
    Z = predict_questions(model, store, questions, args.eval_moves)
    np.savez(out / f"val_question_logits_{tag(args)}.npz", question_id=q.question_id.values.astype(str), logits=Z)

    S = torch.log_softmax(torch.from_numpy(Z).double(), 1).numpy()
    P = np.exp(S)
    rows = [{"method": f"agg_{tag(args)}+argmax", **summarize(decide_argmax(P), true, sizes)},
            {"method": f"agg_{tag(args)}+expected", **summarize(decide_expected(P), true, sizes)}]
    half = np.random.default_rng(0).permutation(len(q)) < len(q) // 2
    for dname, dec in (("argmax", decide_argmax), ("expected", decide_expected)):
        pred = np.zeros(len(q), dtype=int)
        for fit, ev in ((half, ~half), (~half, half)):
            for n in QUESTION_SIZES:
                f_m, e_m = fit & (sizes == n), ev & (sizes == n)
                if f_m.any() and e_m.any():
                    pred[e_m] = dec(apply_calibration(S[e_m], fit_calibration(S[f_m], true[f_m])))
        rows.append({"method": f"agg_{tag(args)}+calib(cv)+{dname}", **summarize(pred, true, sizes)})
    res = pd.DataFrame(rows)
    cols = ["method", "score", "exact", "within1"] + [f"score_n{n}" for n in QUESTION_SIZES]
    print(res[cols].round(4).to_string(index=False))
    res.to_csv(out / f"eval_{tag(args)}.csv", index=False)


def log_softmax_np(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def cmd_combo(args):
    """驗證折上評估「聚合模型 + 逐盤模型」的組合，並輸出此組合專用的校準參數。
    組合定義（與 make_submission.py 相同）：S = w * log_softmax(聚合模型題目 logits)
    + (1 - w) * 各盤 log 機率的平均（多個逐盤模型時先依 ensemble_logits 的方式逐盤合併）。"""
    from eval_questions import apply_calibration, fit_calibration
    out = agg_dir(args.val_fold)
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    true, sizes = q.rank_id.values, q.num_games.values
    a = np.load(out / f"val_question_logits_{tag(args)}.npz")
    assert (a["question_id"] == q.question_id.values.astype(str)).all()
    S_agg = log_softmax_np(a["logits"].astype(np.float64))
    if args.games_npz:
        data = [np.load(p) for p in args.games_npz]
        z = sum(log_softmax_np(d["logits"].astype(np.float64)) / len(data) for d in data)
        lp = dict(zip(data[0]["gids"].tolist(), log_softmax_np(z)))
        S_games = np.stack([np.mean([lp[g] for g in gids], 0) for gids in q.gids.values])
    else:
        S_games = np.zeros_like(S_agg)
    half = np.random.default_rng(0).permutation(len(q)) < len(q) // 2
    for w in args.w_list:
        S = w * S_agg + (1 - w) * S_games
        res = {}
        for dname, dec in (("argmax", decide_argmax), ("expected", decide_expected)):
            pred = np.zeros(len(q), dtype=int)
            for fit, ev in ((half, ~half), (~half, half)):
                for n in QUESTION_SIZES:
                    f_m, e_m = fit & (sizes == n), ev & (sizes == n)
                    if f_m.any() and e_m.any():
                        pred[e_m] = dec(apply_calibration(S[e_m], fit_calibration(S[f_m], true[f_m])))
            res[dname] = summarize(pred, true, sizes)
        r = res["expected"]
        print(f"w_agg={w:.2f}  校準+argmax {res['argmax']['score']:.4f}  校準+期望分數 {r['score']:.4f}  "
              + "  ".join(f"n{n} {r[f'score_n{n}']:.4f}" for n in QUESTION_SIZES), flush=True)
    w = args.w
    S = w * S_agg + (1 - w) * S_games
    calib = {str(n): fit_calibration(S[sizes == n], true[sizes == n]).tolist() for n in QUESTION_SIZES}
    calib["_meta"] = {"val_fold": args.val_fold, "arch": tag(args), "w_agg": w,
                      "games_npz": [str(p) for p in args.games_npz]}
    path = args.calib_out or str(out / f"combo_calib_{tag(args)}_w{int(round(w * 100))}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(calib, fh, ensure_ascii=False, indent=1)
    print(f"校準參數（w_agg={w}）寫出 {path}", flush=True)


def cmd_test_logits(args):
    """讀官方測試檔：凍結逐手模型抽 embedding（暫存於 work prefix），再用聚合模型輸出每題 logits。"""
    from pathlib import Path

    from src.data import read_questions
    from src.go import parse_sgf
    from train_move import make_model
    out = agg_dir(args.val_fold)
    test, games = read_questions(args.questions)
    n_moves = np.array([len(parse_sgf(s)[0]) for s in games.sgf])
    model = make_model(args)
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cpu"))
    model.eval()
    prefix = Path(args.work_prefix) if args.work_prefix else out / "test"
    off = extract_split(model, MoveEvalDataset(games.color.values, sgfs=games.sgf.values),
                        games.color.values, n_moves, prefix, args.workers)
    np.savez(f"{prefix}_meta.npz", gids=np.arange(len(games)), offsets=off)
    opp_prefix = None
    if args.opp:
        opp_prefix = Path(f"{prefix}_opp")
        oc = 1 - games.color.values
        off = extract_split(model, MoveEvalDataset(oc, sgfs=games.sgf.values), oc, n_moves, opp_prefix, args.workers)
        np.savez(f"{opp_prefix}_meta.npz", gids=np.arange(len(games)), offsets=off)
    store = EmbStore(prefix, opp_prefix)
    rows = games.groupby("question_id", sort=False).indices
    questions = [list(rows[qid]) for qid in test.question_id]
    agg = build(args, store.emb.shape[1])
    agg.load_state_dict(torch.load(out / f"agg_{tag(args)}_best.pth", map_location="cpu"))
    Z = predict_questions(agg, store, questions, args.eval_moves)
    np.savez(args.out, qids=test.question_id.values.astype(str), num_games=test.num_games.astype(int).values,
             logits=Z)
    print(f"{len(test)} 題、{len(games):,} 盤，寫出 {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "train", "eval", "combo", "test-logits"):
        p = sub.add_parser(name)
        p.add_argument("--val-fold", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        if name in ("extract", "test-logits"):
            p.add_argument("--ckpt-path", required=True, help="凍結的逐手模型")
            p.add_argument("--blocks", type=int, default=10)
            p.add_argument("--channels", type=int, default=128)
            p.add_argument("--workers", type=int, default=6)
        if name == "extract":
            p.add_argument("--cap", type=int, default=20, help="每位玩家每種執色最多抽幾盤")
            p.add_argument("--opponent", action="store_true", help="沿用已抽取的盤，改抽對手視角的逐手資料")
        else:
            p.add_argument("--arch", choices=["tf", "attn"], default="tf")
            p.add_argument("--d", type=int, default=128)
            p.add_argument("--layers", type=int, default=2)
            p.add_argument("--opp", action="store_true", help="同時使用對手的逐手資料（需先 extract --opponent）")
            p.add_argument("--eval-moves", type=int, default=0, help="評估時每盤最多幾手（0 = 全部）")
            p.add_argument("--tag-suffix", default="",
                           help="接在模型代號後的字串，實驗版用來避免覆蓋正式檔（例如 _m128）")
        if name == "train":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--steps", type=int, default=1000, help="每 epoch 幾個 batch")
            p.add_argument("--batch", type=int, default=16, help="每個 batch 幾題")
            p.add_argument("--train-moves", type=int, default=64, help="訓練時每盤隨機取幾手")
            p.add_argument("--lr", type=float, default=3e-4)
            p.add_argument("--wd", type=float, default=0.01)
            p.add_argument("--holdout-questions", type=int, default=1000)
        if name == "combo":
            p.add_argument("--games-npz", nargs="*", default=[], help="驗證折逐盤分數（例如 cosine 整盤模型）")
            p.add_argument("--w-list", nargs="+", type=float, default=[0.0, 0.3, 0.5, 0.7, 1.0])
            p.add_argument("--w", type=float, default=0.5, help="輸出校準參數用的聚合模型權重")
            p.add_argument("--calib-out", default=None)
        if name == "test-logits":
            p.add_argument("--questions", nargs="+", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--work-prefix", default=None, help="測試題 embedding 暫存位置（預設 agg\\foldK\\test）")
    args = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "eval": cmd_eval, "combo": cmd_combo,
     "test-logits": cmd_test_logits}[args.cmd](args)


if __name__ == "__main__":
    main()
