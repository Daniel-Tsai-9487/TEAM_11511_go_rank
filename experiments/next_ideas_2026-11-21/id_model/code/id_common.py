# -*- coding: utf-8 -*-
"""玩家辨認模型（id_model）共用程式：路徑、資料載入（整批放進顯示卡）、對稱表、Transformer 模型、批次建構、推論與指標。

設計摘要
  輸入：一盤棋前 L = 160 手（雙方交錯），token 為落點 0..360、虛手 361、填補 362。
  每個 token 另有：手順位置（學習式）、「是不是被辨認那一方下的」旗標、下這手的執色、是否做過對稱增強、是否 solo 模式。
  solo 模式：另一方的 token 不能當作 attention 的 key（模型看不到另一方的棋），只靠被辨認方自己的落子辨認；
            full 模式：雙方都看得到。訓練時各 50% 隨機，推論兩種都輸出。
  對稱增強：每個訓練樣本有 sym_prob 的機率套用 7 種非恆等對稱之一，並讓模型知道「這是增強」（aug 旗標）；
            推論時恆等對稱、aug = 0（保留落子方位偏好），另可做 7 種對稱的測試時平均（TTA）。
  池化：只對被辨認方的 token 做遮罩平均。輸出：8,007 類玩家分類頭、10 類等級輔助頭。
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L = 160
PAD = 362
NTOK = 363
PASS = 361
LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
TOPK = 64

CODE = Path(__file__).resolve().parent
BUNDLE = Path(os.environ.get("ID_BUNDLE", str(CODE.parent)))
DATA = Path(os.environ.get("ID_DATA", str(BUNDLE / "data")))
RUN = Path(os.environ.get("ID_RUN", str(BUNDLE / "run")))

DEFAULT_CFG = dict(layers=8, d=512, heads=8, ff=4, drop=0.1, batch=256, lr=5e-4, wd=0.05, label_smooth=0.05, rank_w=0.3,
                   p_sym=0.5, p_solo=0.5, p_trunc=0.25, ema=0.9995, warmup=1500, min_lr_ratio=0.02, clip=1.0, seed=20261121,
                   ng=1, ng_buckets=1 << 20, ng_dim=64, p_idrop=0.1, lr_ng_mult=4.0)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Log:
    """同時寫到畫面與檔案（每行立即寫出）。"""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.t0 = time.time()

    def __call__(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def make_symt():
    """(8, 363) 對稱查表：第 t 種對稱把落點（含虛手 361、填補 362）映射到新落點。與 build_profiles.py 的 SYM 同定義。"""
    r, c = np.arange(361) // 19, np.arange(361) % 19
    out = []
    for t in range(8):
        rr, cc = r.copy(), c.copy()
        if t & 1:
            cc = 18 - cc
        if t & 2:
            rr = 18 - rr
        if t & 4:
            rr, cc = cc, rr
        out.append(np.concatenate([rr * 19 + cc, [PASS, PAD]]))
    return torch.tensor(np.stack(out), dtype=torch.long)


# ----------------------------------------------------------------------------------------------------------------------
# 資料
# ----------------------------------------------------------------------------------------------------------------------
class GameSet:
    """一批棋局的棋步（前 L 手）與執色，整批放在顯示卡上。mv：int16（-1 為填補）；co：int8（-1 為填補）；tc：目標方執色。"""

    def __init__(self, mv, co, tc, device):
        self.device = device
        self.mv = torch.from_numpy(np.ascontiguousarray(mv)).to(device)
        self.co = torch.from_numpy(np.ascontiguousarray(co)).to(device)
        self.tc = torch.from_numpy(np.ascontiguousarray(tc).astype(np.int64)).to(device)
        self.n = len(tc)


def load_games_meta(data_dir=None):
    d = Path(data_dir or DATA)
    g = dict(np.load(d / "games.npz"))
    p = dict(np.load(d / "players.npz", allow_pickle=False))
    return g, p


def load_main_set(device, data_dir=None, rows=None):
    """100 萬盤（或指定列）的 GameSet。rows 指定時只載入這些列（冒煙測試用），列號對應 rows 的順序。"""
    d = Path(data_dir or DATA)
    mv = np.load(d / "moves160.npy", mmap_mode="r")
    co = np.load(d / "colors160.npy", mmap_mode="r")
    g = np.load(d / "games.npz")
    tc = g["color"]
    if rows is not None:
        mv, co, tc = np.asarray(mv[rows]), np.asarray(co[rows]), tc[rows]
    return GameSet(np.asarray(mv), np.asarray(co), tc, device)


def load_test_set(device, data_dir=None):
    d = Path(data_dir or DATA)
    t = np.load(d / "test160.npz", allow_pickle=False)
    return GameSet(t["moves"], t["colors"], t["color"], device), t


def pools(g):
    """訓練池、留出池（列號）。只用 HD 0、1 且沒有標記為壞的盤；驗證題用過的棋局（qgame）一律不進辨認模型的訓練。"""
    usable = (g["hd"] <= 1) & (g["bad"] == 0)
    train = usable & ~g["qgame"] & ~g["holdout"]
    hold = usable & ~g["qgame"] & g["holdout"]
    return np.flatnonzero(train), np.flatnonzero(hold)



# ----------------------------------------------------------------------------------------------------------------------
# 雜湊 n-gram 特徵分支（fastText 式）：被辨認方自己的前幾手、連續 2 與 3 手、對上一手的回應、前 8 手（雙方）等「記號」，
# 原始座標版與 8 種對稱取最小的正規化版各一組（對應 T1 的 raw_own、can_own、joseki、resp、raw_seq、can_seq、rawpos 等記號族），
# 雜湊到 ng_buckets 個桶，每族各自取平均後串接。增強樣本（aug）不使用原始座標版；solo 模式不使用牽涉另一方落子的族。
# ----------------------------------------------------------------------------------------------------------------------
K_OWN = 48
NG_FAMS = [("raw_pre", 8), ("can_pre", 7), ("raw_bi", K_OWN - 1), ("can_bi", K_OWN - 1), ("raw_tri", K_OWN - 2), ("can_tri", K_OWN - 2),
           ("raw_pos", 20), ("raw_resp", K_OWN), ("can_resp", K_OWN), ("raw_seq", 7), ("can_seq", 6)]
NG_SIZES = [n for _, n in NG_FAMS]
NG_TOTAL = sum(NG_SIZES)
_A = 0x2545F4914F6CDD1D
_M = 0x1E3779B97F4A7C15


def _mix(h):
    h = h ^ (h >> 31)
    h = h * _M
    return h ^ (h >> 29)


def _prefix(tok, kmin, kmax):
    """tok (..., >= kmax)：前 k 手（k = kmin..kmax）的雜湊，回傳 (..., kmax - kmin + 1)。"""
    h = torch.zeros(tok.shape[:-1], dtype=torch.long, device=tok.device)
    outs = []
    for k in range(1, kmax + 1):
        h = _mix(h * _A + tok[..., k - 1] + 1)
        if k >= kmin:
            outs.append(h)
    return torch.stack(outs, -1)


def _gram(T, n):
    m = T.shape[-1] - n + 1
    h = torch.zeros(T.shape[:-1] + (m,), dtype=torch.long, device=T.device)
    for j in range(n):
        h = _mix(h * _A + T[..., j:j + m] + 1)
    return h


def _pair(a, b):
    return _mix(_mix(a + 1) * _A + b + 1)


def ngram_ids(tokraw, valid, colr, side, solo, aug, symt, nb):
    """tokraw (B, L) 原始（未對稱）落點、valid、colr (B, L) 執色、side (B,)、solo (B,) bool、aug (B,) bool -> (B, NG_TOTAL) 桶編號（0 = 無效）。"""
    dev = tokraw.device
    flag = valid & (colr == side[:, None])
    order = torch.argsort((~flag).to(torch.int8), dim=1, stable=True)[:, :K_OWN]
    o_ok = torch.gather(flag, 1, order)
    padK = torch.full_like(order, PAD)
    o_tok = torch.where(o_ok, torch.gather(tokraw, 1, order), padK)
    pidx = (order - 1).clamp(min=0)
    p_ok = o_ok & (order >= 1) & torch.gather(valid, 1, pidx)
    p_tok = torch.where(p_ok, torch.gather(tokraw, 1, pidx), padK)
    O, Pv = symt[:, o_tok], symt[:, p_tok]          # (8, B, K)
    S = symt[:, tokraw[:, :8]]                       # (8, B, 8)
    s_ok = valid[:, :8]
    fams = []                                        # (hash (B, n), ok (B, n), 原始座標版?, 牽涉另一方?)
    fams.append((_prefix(O[0], 1, 8), o_ok[:, :8], True, False))
    fams.append((torch.stack([_prefix(O[t], 2, 8) for t in range(8)]).min(0).values, o_ok[:, 1:8], False, False))
    fams.append((_gram(O[0], 2), o_ok[:, 1:], True, False))
    fams.append((torch.stack([_gram(O[t], 2) for t in range(8)]).min(0).values, o_ok[:, 1:], False, False))
    fams.append((_gram(O[0], 3), o_ok[:, 2:], True, False))
    fams.append((torch.stack([_gram(O[t], 3) for t in range(8)]).min(0).values, o_ok[:, 2:], False, False))
    fams.append((_mix(torch.arange(1, 21, device=dev)[None, :] * 1000003 + o_tok[:, :20]), o_ok[:, :20], True, False))
    fams.append((_pair(Pv[0], O[0]), p_ok, True, True))
    fams.append((torch.stack([_pair(Pv[t], O[t]) for t in range(8)]).min(0).values, p_ok, False, True))
    fams.append((_prefix(S[0], 2, 8), s_ok[:, 1:8], True, True))
    fams.append((torch.stack([_prefix(S[t], 3, 8) for t in range(8)]).min(0).values, s_ok[:, 2:8], False, True))
    outs = []
    for i, (h, ok, raw, both) in enumerate(fams):
        if raw:
            ok = ok & ~aug[:, None]
        if both:
            ok = ok & ~solo[:, None]
        b = 1 + torch.remainder(_mix(h + (i + 1) * 0x51ED27), nb - 1)
        outs.append(torch.where(ok, b, torch.zeros_like(b)))
    return torch.cat(outs, 1)


# ----------------------------------------------------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.h, self.p = h, p
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, ff * d), nn.Linear(ff * d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class IdNet(nn.Module):
    def __init__(self, nplayers, layers=8, d=512, heads=8, ff=4, drop=0.1, ng=0, ng_buckets=1 << 20, ng_dim=64):
        super().__init__()
        self.use_ng = bool(ng)
        self.tok, self.pos = nn.Embedding(NTOK, d), nn.Embedding(L, d)
        self.flag, self.col, self.aug, self.solo = (nn.Embedding(2, d) for _ in range(4))
        self.blocks = nn.ModuleList([Block(d, heads, ff, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.cls, self.rk = nn.Linear(d, nplayers), nn.Linear(d, 10)
        if self.use_ng:
            self.ng_emb = nn.Embedding(ng_buckets, ng_dim, padding_idx=0)
            self.ng_ln = nn.LayerNorm(len(NG_SIZES) * ng_dim)
            self.ng_proj = nn.Linear(len(NG_SIZES) * ng_dim, d)
        self.apply(self._init)
        if self.use_ng:
            with torch.no_grad():
                self.ng_emb.weight[0].zero_()

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, tok, flag, colr, keyok, aug, solo, ng=None):
        B, T = tok.shape
        x = (self.tok(tok) + self.pos.weight[:T][None] + self.flag(flag.long()) + self.col(colr)
             + (self.aug(aug.long()) + self.solo(solo.long()))[:, None])
        mask = keyok[:, None, None, :]
        for b in self.blocks:
            x = b(x, mask)
        x = self.ln(x)
        w = flag.unsqueeze(-1).to(x.dtype)
        pooled = (x * w).sum(1) / w.sum(1).clamp(min=1.0)
        if self.use_ng and ng is not None:
            e = self.ng_emb(ng)
            ok = (ng > 0).to(e.dtype).unsqueeze(-1)
            feats, a = [], 0
            for n in NG_SIZES:
                feats.append(e[:, a:a + n].sum(1) / ok[:, a:a + n].sum(1).clamp(min=1.0))
                a += n
            pooled = pooled + self.ng_proj(self.drop(self.ng_ln(torch.cat(feats, 1))))
        pooled = self.drop(pooled)
        return self.cls(pooled), self.rk(pooled)


def build_model(nplayers, cfg, device):
    return IdNet(nplayers, cfg["layers"], cfg["d"], cfg["heads"], cfg["ff"], cfg["drop"], cfg.get("ng", 0), cfg.get("ng_buckets", 1 << 20),
                 cfg.get("ng_dim", 64)).to(device)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------------------------------------------------
# 批次建構（全在顯示卡上）
# ----------------------------------------------------------------------------------------------------------------------
def prep(mv, co, side, sym, solo, symt, trunc=None):
    """mv (B, L) int16、co (B, L) int8、side (B,) 被辨認方執色、sym (B,) 對稱編號、solo (B,) bool、trunc (B,) 只用前 trunc 手。
    回傳 tok、flag、colr、keyok（attention 可用的 key）、tokraw（未對稱的落點）、valid。"""
    valid = mv >= 0
    if trunc is not None:
        valid = valid & (torch.arange(mv.shape[1], device=mv.device)[None, :] < trunc[:, None])
    tokraw = torch.where(valid, mv.long(), torch.full_like(mv, PAD, dtype=torch.long))
    tok = symt[sym[:, None], tokraw]
    colr = co.clamp(min=0).long()
    flag = valid & (colr == side[:, None])
    keyok = valid & (flag | ~solo[:, None])
    return tok, flag, colr, keyok, tokraw, valid


def make_train_batch(G, rows, player_t, rank_t, cfg, symt, gen):
    dev = G.device
    B = len(rows)
    mv, co, side = G.mv[rows], G.co[rows], G.tc[rows]
    r = torch.rand(B, 3, device=dev, generator=gen)
    sym = torch.where(r[:, 0] < cfg["p_sym"], torch.randint(1, 8, (B,), device=dev, generator=gen), torch.zeros(B, dtype=torch.long, device=dev))
    solo = r[:, 1] < cfg["p_solo"]
    trunc = torch.where(r[:, 2] < cfg["p_trunc"], torch.randint(60, L + 1, (B,), device=dev, generator=gen), torch.full((B,), L, device=dev))
    tok, flag, colr, keyok, tokraw, valid = prep(mv, co, side, sym, solo, symt, trunc)
    ng = None
    if cfg.get("ng", 0):
        ng = ngram_ids(tokraw, valid, colr, side, solo, sym > 0, symt, cfg["ng_buckets"])
        if cfg.get("p_idrop", 0) > 0:
            ng = torch.where(torch.rand(ng.shape, device=dev, generator=gen) < cfg["p_idrop"], torch.zeros_like(ng), ng)
    return tok, flag, colr, keyok, sym > 0, solo, player_t[rows], rank_t[rows], ng


def view_list(view):
    """測試時視角：id = 恆等且 aug 0；tta7 = 7 種非恆等對稱（aug 1）；id+tta7 = 兩者 logits 各占一半。"""
    return {"id": [(0, 0)], "tta7": [(s, 1) for s in range(1, 8)], "id+tta7": [(0, 0)] + [(s, 1) for s in range(1, 8)]}[view]


@torch.no_grad()
def forward_views(model, G, rows, side, solo, view, symt):
    """rows (b,) 顯示卡上的列號；side (b,) 被辨認方執色；solo 為 bool。回傳 (玩家 logits (b, P) float32, 等級頭 logits (b, 10) float32)。"""
    mv, co = G.mv[rows], G.co[rows]
    b = len(rows)
    solo_t = torch.full((b,), bool(solo), dtype=torch.bool, device=mv.device)
    outs = {}
    for s, a in view_list(view):
        symv = torch.full((b,), s, dtype=torch.long, device=mv.device)
        tok, flag, colr, keyok, tokraw, valid = prep(mv, co, side, symv, solo_t, symt)
        augv = torch.full((b,), a, device=mv.device)
        ng = ngram_ids(tokraw, valid, colr, side, solo_t, augv > 0, symt, model.ng_emb.num_embeddings) if model.use_ng else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mv.is_cuda):
            lg, rk = model(tok, flag, colr, keyok, augv, solo_t, ng)
        outs[(s, a)] = (lg.float(), rk.float())
    if view == "id":
        return outs[(0, 0)]
    tta = [v for k, v in outs.items() if k != (0, 0)]
    lg_t, rk_t = sum(v[0] for v in tta) / len(tta), sum(v[1] for v in tta) / len(tta)
    if view == "tta7":
        return lg_t, rk_t
    return 0.5 * outs[(0, 0)][0] + 0.5 * lg_t, 0.5 * outs[(0, 0)][1] + 0.5 * rk_t


def iter_logits(model, G, rows, side, solo, view, symt, bs=512):
    """逐批產生 (起點, logits, 等級頭 logits)。rows、side 為 numpy。"""
    model.eval()
    dev = G.device
    for s in range(0, len(rows), bs):
        r = torch.as_tensor(rows[s:s + bs], dtype=torch.long, device=dev)
        sd = torch.as_tensor(side[s:s + bs], dtype=torch.long, device=dev)
        lg, rk = forward_views(model, G, r, sd, solo, view, symt)
        yield s, lg, rk


# ----------------------------------------------------------------------------------------------------------------------
# 後處理（遮罩、溫度、前 64 名、等級分布）
# ----------------------------------------------------------------------------------------------------------------------
def postprocess(lg, rk, tau, rank_onehot, mask_idx=None, true_idx=None, topk=TOPK):
    """lg (b, P) 玩家 logits；rk (b, 10) 等級頭 logits；tau 溫度；rank_onehot (P, 10)；
    mask_idx (b,) 要遮掉的類別（驗證題的 T；-1 表示不遮）；true_idx (b,) 另外回報其未遮罩機率與名次（只在驗證題）。
    回傳 dict：top_id、top_p、rdist（遮罩後完整後驗的等級分布）、ent（nats）、pmax、rankhead、mass（前 topk 名機率和）、ptrue、rktrue。"""
    z = lg / tau
    out = {}
    if true_idx is not None:
        ti = true_idx.clamp(min=0)
        p_un = torch.softmax(z, 1)
        out["ptrue"] = p_un.gather(1, ti[:, None])[:, 0]
        out["rktrue"] = (z > z.gather(1, ti[:, None])).sum(1) + 1
        del p_un
    if mask_idx is not None:
        m = mask_idx >= 0
        z = z.clone()
        rows = torch.arange(len(z), device=z.device)[m]
        z[rows, mask_idx[m]] = float("-inf")
    p = torch.softmax(z, 1)
    tp, ti_ = p.topk(topk, 1)
    out["top_id"] = ti_.to(torch.int16)
    out["top_p"] = tp
    out["rdist"] = p @ rank_onehot
    out["ent"] = -(p * torch.log(p.clamp(min=1e-30))).sum(1)
    out["pmax"] = tp[:, 0]
    out["mass"] = tp.sum(1)
    out["rankhead"] = torch.softmax(rk, 1)
    return out


@torch.no_grad()
def holdout_eval(model, G, rows, player, rank, rank_onehot, symt, mode_solo, view="id", taus=None, bs=512, tau=None):
    """留出集上的辨認指標（被辨認方 = 該盤標籤玩家那一方）。mode_solo：True 看不到另一方。
    taus：給一串溫度時同時回傳各溫度的平均 NLL（用於校準）。tau：回報 pmax 可靠度表時用的溫度（預設 1）。"""
    n = len(rows)
    side = G.tc[torch.as_tensor(rows, device=G.device)].cpu().numpy()
    y = torch.as_tensor(player[rows], dtype=torch.long, device=G.device)
    yr = torch.as_tensor(rank[rows], dtype=torch.long, device=G.device)
    nll = np.zeros(len(taus)) if taus is not None else None
    hit = {1: 0, 5: 0, 20: 0}
    rk_exact = rk_near = head_exact = rdist_exact = 0
    top1 = np.zeros(n, np.int64)
    pm = np.zeros(n, np.float32)
    tn = 1.0 if tau is None else tau
    prank = rank_onehot.argmax(1)
    for s, lg, rkl in iter_logits(model, G, rows, side, mode_solo, view, symt, bs):
        e = min(n, s + len(lg))
        yy, yyr = y[s:e], yr[s:e]
        _, t20 = lg.topk(20, 1)
        eq = t20 == yy[:, None]
        for k in hit:
            hit[k] += int(eq[:, :k].any(1).sum())
        top1[s:e] = t20[:, 0].cpu().numpy()
        pr = torch.softmax(lg / tn, 1)
        pm[s:e] = pr.max(1).values.cpu().numpy()
        rtop = prank[t20[:, 0]]
        rk_exact += int((rtop == yyr).sum())
        rk_near += int(((rtop - yyr).abs() <= 1).sum())
        head_exact += int((rkl.argmax(1) == yyr).sum())
        rdist_exact += int(((pr @ rank_onehot).argmax(1) == yyr).sum())
        if taus is not None:
            gl = lg.gather(1, yy[:, None])[:, 0]
            for j, t in enumerate(taus):
                nll[j] += float((torch.logsumexp(lg / t, 1) - gl / t).sum())
    res = dict(n=n, top1=hit[1] / n, top5=hit[5] / n, top20=hit[20] / n, rank_exact=rk_exact / n, rank_near=rk_near / n,
               head_exact=head_exact / n, rdist_exact=rdist_exact / n, pred_top1=top1, pmax=pm)
    if taus is not None:
        res["nll"] = nll / n
    return res


def fmt_eval(name, r, nll1=None):
    s = (f"{name}：n {r['n']:,}；top-1 {r['top1']:.4f}、top-5 {r['top5']:.4f}、top-20 {r['top20']:.4f}；"
         f"第一名候選的等級完全對 {r['rank_exact']:.4f}、差一級內 {r['rank_near']:.4f}；後驗等級分布 argmax 完全對 {r['rdist_exact']:.4f}；等級輔助頭完全對 {r['head_exact']:.4f}")
    if nll1 is not None:
        s += f"；NLL {nll1:.3f}"
    return s


def system_info():
    d = dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, gpu_gb=round(p.total_memory / 2 ** 30, 1))
    return d


def jdump(obj, path):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def half_sd(sd):
    """檢查點只存 fp16 的 EMA 權重（檔案減半；載入時會自動轉回 fp32）。"""
    return {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
