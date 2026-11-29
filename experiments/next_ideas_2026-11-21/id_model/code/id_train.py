# -*- coding: utf-8 -*-
"""玩家辨認模型訓練（可中斷接續）。

排程：進度 p = max(步數 / 總步數, 已用秒數 / 預算秒數)，學習率依 p 做線性暖機加 cosine 衰減，p >= 1 時結束。
      總步數 = min(EPOCHS x 訓練盤數 / batch, 無)；預算秒數 = HOURS x 3600。兩個上限哪個先到哪個為準。
存檔：run/<名稱>/last.pt 每 15 分鐘（原子寫入）；best.pt 為留出集 NLL 最佳的 EMA 權重；
      建立 run/<名稱>/STOP 空檔（或 run/STOP）會在下一步存檔後結束。
留出集評估：第 10 分鐘（快速檢查）、第 30 分鐘、第 60 分鐘（完整，寫 eval_1h.txt）、之後每 EVAL_MIN 分鐘。
"""
import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import id_common as C  # noqa: E402

T1_REF = "T1 單盤 A 世界本人排名：top-1 0.125、top-5 0.248、top-20 0.381（8 族記號輪廓、約 7,900 個同執色候選、本人輪廓已扣掉該盤）"


def lr_at(step, p, cfg):
    w = min(1.0, (step + 1) / max(1, cfg["warmup"]))
    cos = cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return cfg["lr"] * w * cos


def make_optimizer(model, cfg):
    dec, nodec = [], []
    for n, p in model.named_parameters():
        (dec if p.ndim >= 2 and "tok" not in n and "pos" not in n and ".flag" not in n and ".col." not in n
         and ".aug" not in n and ".solo" not in n and not n.startswith(("tok", "pos", "flag", "col", "aug", "solo")) else nodec).append(p)
    groups = [dict(params=dec, weight_decay=cfg["wd"], lr_mult=1.0), dict(params=nodec, weight_decay=0.0, lr_mult=1.0)]
    ngp = [q for n, q in model.named_parameters() if n.startswith("ng_emb")]
    if ngp:
        ids = {id(q) for q in ngp}
        for gr in groups[:2]:
            gr["params"] = [q for q in gr["params"] if id(q) not in ids]
        groups.append(dict(params=ngp, weight_decay=0.0, lr_mult=cfg.get("lr_ng_mult", 4.0)))
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=(0.9, 0.98), fused=torch.cuda.is_available())


def eval_both(ema, G, hold, player, rank, rank_onehot, symt, view="id", taus=None):
    res = {}
    for name, solo in (("solo", True), ("full", False)):
        res[name] = C.holdout_eval(ema, G, hold, player, rank, rank_onehot, symt, solo, view, taus=taus)
    return res


def train(cfg, G, g, p, out_dir, hours, epochs, log, device="cuda", eval_min=60, max_steps=None, quick_eval_games=None, eval1h_path=None):
    """G：主資料 GameSet；g：games.npz 內容（已與 G 的列對齊）；p：players.npz 內容。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, hold_rows = C.pools(g)
    if quick_eval_games:
        hold_rows = hold_rows[:quick_eval_games]
    player = g["player_idx"].astype(np.int64)
    rank = g["rank_id"].astype(np.int64)
    nplayers = int(p["player_rank"].shape[0])
    rank_onehot = torch.zeros(nplayers, 10, device=device)
    rank_onehot[torch.arange(nplayers), torch.as_tensor(p["player_rank"], dtype=torch.long)] = 1.0
    player_t = torch.as_tensor(player, device=device)
    rank_t = torch.as_tensor(rank, device=device)
    symt = C.make_symt().to(device)
    n_train = len(train_rows)
    steps_per_epoch = n_train // cfg["batch"]
    total_steps = int(epochs * steps_per_epoch)
    if max_steps:
        total_steps = min(total_steps, max_steps)
    budget = hours * 3600.0
    log(f"訓練盤數 {n_train:,}、留出盤數 {len(hold_rows):,}、玩家 {nplayers:,}；batch {cfg['batch']}、每輪 {steps_per_epoch:,} 步、"
        f"總步數上限 {total_steps:,}（{epochs} 輪）、時間上限 {hours:.2f} 小時")
    torch.manual_seed(cfg["seed"])
    model = C.build_model(nplayers, cfg, device)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = make_optimizer(model, cfg)
    log(f"模型參數 {C.count_params(model) / 1e6:.1f} M；配置 {cfg}")

    st = dict(step=0, elapsed=0.0, best_nll=1e9, best_step=-1, evals_done=[], one_hour_done=False, last_save=0.0, samples=0)
    last = out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        st.update(ck["state"])
        log(f"從 last.pt 接續：步 {st['step']:,}、已用 {st['elapsed'] / 3600:.2f} 小時、最佳 NLL {st['best_nll']:.4f}（步 {st['best_step']}）")
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["seed"] + st["step"])
    tr_t = torch.as_tensor(train_rows, device=device)
    perm, pos = None, 0

    ema_params, params = list(ema.parameters()), list(model.parameters())
    csv_path = out_dir / "train_log.csv"
    if not csv_path.exists():
        csv_path.write_text("time,step,epoch,progress,elapsed_h,lr,loss_player,loss_rank,acc_train,samples_per_s,gpu_gb\n", encoding="utf-8")
    ev_csv = out_dir / "eval_log.csv"
    if not ev_csv.exists():
        ev_csv.write_text("time,step,elapsed_h,solo_top1,solo_top5,solo_top20,solo_nll,full_top1,full_top5,full_top20,full_nll\n", encoding="utf-8")

    def save(tag="last"):
        C.atomic_save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), state=st, cfg=cfg), out_dir / f"{tag}.pt")

    def do_eval(full):
        t0 = time.time()
        r = eval_both(ema, G, hold_rows, player, rank, rank_onehot, symt, "id", taus=[1.0])
        s, f = r["solo"], r["full"]
        with open(ev_csv, "a", encoding="utf-8") as fh:
            fh.write(f"{C.now()},{st['step']},{st['elapsed'] / 3600:.3f},{s['top1']:.4f},{s['top5']:.4f},{s['top20']:.4f},{s['nll'][0]:.4f},"
                     f"{f['top1']:.4f},{f['top5']:.4f},{f['top20']:.4f},{f['nll'][0]:.4f}\n")
        log(f"[留出集] 步 {st['step']:,}、已用 {st['elapsed'] / 3600:.2f} 小時（EMA 權重，用時 {time.time() - t0:.0f} 秒）")
        log("  " + C.fmt_eval("solo", s, s["nll"][0]))
        log("  " + C.fmt_eval("full", f, f["nll"][0]))
        if s["nll"][0] < st["best_nll"]:
            st["best_nll"], st["best_step"] = float(s["nll"][0]), st["step"]
            C.atomic_save(dict(ema=C.half_sd(ema.state_dict()), cfg=cfg, state=dict(st), eval=dict(solo={k: v for k, v in s.items() if not hasattr(v, "shape")},
                                                                                         full={k: v for k, v in f.items() if not hasattr(v, "shape")})),
                          out_dir / "best.pt")
            log(f"  最佳 NLL 更新為 {st['best_nll']:.4f}，已存 best.pt")
        if full and not st["one_hour_done"] and eval1h_path is not None:
            lines = [f"玩家辨認模型 留出集評估（訓練 {st['elapsed'] / 3600:.2f} 小時、步 {st['step']:,}、EMA 權重）",
                     f"留出集：每位玩家非驗證題棋局隨機留出約 3%，共 {len(hold_rows):,} 盤；被辨認方 = 該盤標籤玩家那一方；候選為全部 {nplayers:,} 位玩家",
                     C.fmt_eval("solo（看不到另一方）", s, s["nll"][0]), C.fmt_eval("full（雙方都看得到）", f, f["nll"][0]),
                     "對照：" + T1_REF + "（兩者條件不完全相同：T1 只比對同執色輪廓；這裡候選含兩種執色但輸入有執色旗標。）"]
            C.atomic_write_text(eval1h_path, "\n".join(lines) + "\n")
            st["one_hour_done"] = True
            log(f"  已寫入 {eval1h_path}")

    HS = float(os.environ.get("ID_EVAL_HOUR_S", 3600))  # 測試用：把「第 1 小時」縮短
    eval_marks = [HS / 6, HS / 2, HS]
    t_start = time.time()
    el0 = st["elapsed"]
    t_last_save = time.time()
    t_log = time.time()
    acc = torch.zeros(4, device=device)
    seen_since = 0
    stop = False
    model.train()
    log("開始訓練")
    while True:
        st["elapsed"] = el0 + (time.time() - t_start)
        prog = max(st["step"] / max(1, total_steps), st["elapsed"] / budget)
        if prog >= 1.0:
            log(f"達到上限（步 {st['step']:,}/{total_steps:,}、{st['elapsed'] / 3600:.2f}/{hours:.2f} 小時），結束訓練")
            break
        if (out_dir / "STOP").exists() or (C.RUN / "STOP").exists():
            log("偵測到 STOP 檔，存檔後結束")
            stop = True
            break
        # 評估
        for mk in eval_marks:
            if st["elapsed"] >= mk and mk not in st["evals_done"]:
                st["evals_done"].append(mk)
                model.eval()
                do_eval(full=(mk == HS))
                model.train()
        if st["elapsed"] >= HS and eval_min > 0:
            k = int((st["elapsed"] - HS) // (eval_min * 60))
            mk = HS + k * eval_min * 60
            if k >= 1 and mk <= st["elapsed"] and mk not in st["evals_done"]:
                st["evals_done"].append(mk)
                model.eval()
                do_eval(full=False)
                model.train()
        if perm is None or pos + cfg["batch"] > len(perm):
            perm, pos = torch.randperm(n_train, device=device, generator=gen), 0
        rows = tr_t[perm[pos:pos + cfg["batch"]]]
        pos += cfg["batch"]
        tok, flag, colr, keyok, aug, solo, yp, yr, ng = C.make_train_batch(G, rows, player_t, rank_t, cfg, symt, gen)
        lr = lr_at(st["step"], prog, cfg)
        for gp in opt.param_groups:
            gp["lr"] = lr * gp.get("lr_mult", 1.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu"):
            lg, rk = model(tok, flag, colr, keyok, aug, solo, ng)
        loss_p = F.cross_entropy(lg.float(), yp, label_smoothing=cfg["label_smooth"])
        loss_r = F.cross_entropy(rk.float(), yr)
        loss = loss_p + cfg["rank_w"] * loss_r
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        opt.step()
        d = min(cfg["ema"], (1 + st["step"]) / (10 + st["step"]))
        with torch.no_grad():
            torch._foreach_mul_(ema_params, d)
            torch._foreach_add_(ema_params, [q.detach() for q in params], alpha=1 - d)
        st["step"] += 1
        st["samples"] += len(rows)
        seen_since += len(rows)
        with torch.no_grad():
            acc += torch.stack([torch.full((), float(len(rows)), device=device), loss_p.detach() * len(rows), loss_r.detach() * len(rows),
                                (lg.argmax(1) == yp).sum().float()])
        if st["step"] % 100 == 0 or (max_steps and st["step"] % 10 == 0):
            n_, lp_, lr_, hit_ = acc.tolist()
            lp, lrk, ac = lp_ / max(n_, 1.0), lr_ / max(n_, 1.0), hit_ / max(n_, 1.0)
            dt = time.time() - t_log
            sps = seen_since / max(dt, 1e-9)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            msg = (f"步 {st['step']:,}/{total_steps:,}｜p {prog:.3f}｜輪 {st['step'] / max(1, steps_per_epoch):.2f}｜已用 {st['elapsed'] / 3600:.2f} h｜lr {lr:.2e}｜"
                   f"損失 {lp:.3f}｜等級損失 {lrk:.3f}｜訓練命中 {ac:.3f}｜{sps:,.0f} 樣本/秒｜顯示卡 {mem:.1f} GB")
            log(msg)
            with open(csv_path, "a", encoding="utf-8") as fh:
                fh.write(f"{C.now()},{st['step']},{st['step'] / max(1, steps_per_epoch):.3f},{prog:.4f},{st['elapsed'] / 3600:.4f},{lr:.3e},{lp:.4f},{lrk:.4f},{ac:.4f},{sps:.0f},{mem:.2f}\n")
            t_log, seen_since = time.time(), 0
            acc.zero_()
            if not math.isfinite(lp):
                log("損失不是有限值，停止（請把 train.log 傳回）")
                stop = True
                break
        if time.time() - t_last_save > float(os.environ.get("ID_SAVE_S", 900)):
            st["last_save"] = st["elapsed"]
            save()
            t_last_save = time.time()
    st["elapsed"] = el0 + (time.time() - t_start)
    save()
    model.eval()
    log("最後一次留出集評估")
    do_eval(full=False)
    save()
    C.atomic_save(dict(ema=C.half_sd(ema.state_dict()), cfg=cfg, state=dict(st)), out_dir / "final.pt")
    log(f"訓練結束：步 {st['step']:,}、已用 {st['elapsed'] / 3600:.2f} 小時；final.pt 與 best.pt（NLL {st['best_nll']:.4f}，步 {st['best_step']}）已存")
    return dict(stopped=stop, step=st["step"], elapsed=st["elapsed"], best_nll=st["best_nll"], best_step=st["best_step"])
