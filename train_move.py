"""逐手棋力模型（每個樣本是目標玩家的一手：下手前的局面 + 本手位置）。

訓練：每盤每個 epoch 隨機抽 k 手，標籤為該玩家等級；8 向對稱增強；warmup + cosine 學習率。
推論：一盤棋所有目標手的 log softmax 取平均，作為該盤的分數，存成與 train_rank.py 相同格式的
npz（gids、logits），可直接交給 eval_questions.py。

輸入特徵消融：--drop 把指定的平面群組在輸入端設為 0（模型結構與參數量不變），群組見 drop_groups。
--hist、--last 改變歷史局面數與最近手數（預設 8、4 即正式的 30 張）；--late-global 把執色與對局進度
兩張常數平面改成最後再進全連接層（晚期融合）。這些設定都存在 config.json，logits 與 test-scores
沒給時沿用訓練時的設定。

讓子實驗（11/02）：--hd-input 多加讓先、讓子數兩張常數平面並以晚期融合進全連接層；
--hd-fix actual|letter 依官方 Q&A 還原讓子棋（補讓子石、黑白對調），值是 CSV color 欄位的慣例。
需要 experiments/hd_v11_2026-11-02/hd_census.py 建立的 cache/hd_v11.npy；測試題從 SGF 的 HD[n] 讀取。

全連接版本（11/04）：--arch mlp 把逐手特徵攤平後直接進全連接層（src/models.py 的 MoveMLP），沒有卷積；
--mlp-drop lib,ones 可真正移除氣數與全 1 平面，--mlp-hidden 與 --mlp-layers 調整隱藏寬度與層數。

用法：
  python train_move.py train  --val-fold 0
  python train_move.py logits --val-fold 0
  python train_move.py train  --run-name move_abl_nolib --blocks 10 --epochs 5 --drop lib --val-fold 0
  python train_move.py train  --run-name move_abl_h16l8 --blocks 10 --epochs 5 --hist 16 --last 8 --val-fold 0
  python train_move.py train  --run-name move_late_global --blocks 10 --epochs 5 --late-global --val-fold 0
  python train_move.py train  --run-name move_hd_input --blocks 10 --epochs 5 --hd-input --val-fold 0
  python train_move.py train  --run-name move_hd_fix --blocks 10 --epochs 5 --hd-fix actual --val-fold 0
  python train_move.py train  --run-name move_mlp --epochs 5 --arch mlp --val-fold 0
  python train_move.py train  --run-name move_mlp23_w353 --epochs 10 --arch mlp --mlp-drop lib,ones --mlp-hidden 353 --min-lr 1e-5 --val-fold 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import NUM_CLASSES, RUNS_DIR
from src.data import (MoveEvalDataset, MoveTrainDataset, collate_moves, load_meta, read_questions,
                      save_test_scores)
from src.go import move_layout
from src.models import MoveMLP, MoveRankNet
from train_rank import DEVICE, fold_assignment, random_d4

DROP_MIN = "hist,lib,last,color,phase"      # 只留目前盤面雙方棋子、本手位置、全 1
INPUT_MASK = None                           # (1, 平面數, 1, 1)，由 set_drop 設定；None 表示不消融
DEFAULTS = {"hist": 8, "last": 4, "late_global": False, "hd_input": False, "hd_fix": None,
            "arch": "cnn", "mlp_drop": None, "mlp_hidden": None,
            "mlp_layers": None}  # 正式設定；MLP None 表示舊預設 2 層、寬度 256
RUNTIME_OVERRIDES_PATH = Path(__file__).resolve().parent / "outputs" / "training_runtime_overrides.json"


def drop_groups(hist=8, last=4):
    """一般 --drop 遮罩群組（見 src/go.py move_features）。目前盤面雙方棋子、本手位置、全 1 不遮罩；
    MLP 若要真正移除氣數與全 1 平面，使用 --mlp-drop lib,ones。
    預設配置：hist 1-7 與 9-15、lib 16-21、last 22-25、color 27、phase 29。"""
    _, played, phase = move_layout(hist, last)
    b = 2 * hist
    return {
        "hist": [*range(1, hist), *range(hist + 1, b)],  # 目前局面以前的雙方棋子
        "lib": list(range(b, b + 6)),                     # 雙方 1/2/3+ 氣
        "last": list(range(b + 6, b + 6 + last)),         # 最近幾手位置
        "color": [played + 1],                            # 執色
        "phase": [phase],                                 # 對局進度
    }


def set_drop(drop, hist=8, last=4):
    global INPUT_MASK
    groups = drop_groups(hist, last)
    planes = sorted({p for g in (drop.split(",") if drop else []) for p in groups[g.strip()]})
    if not planes:
        INPUT_MASK = None
        return planes
    mask = torch.ones(1, move_layout(hist, last)[0], 1, 1, device=DEVICE)  # 不支援和 --hd-input 同時使用
    mask[:, planes] = 0
    INPUT_MASK = mask
    return planes


def run_dir(args):
    d = RUNS_DIR / args.run_name / f"fold{args.val_fold}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def layout(args):
    """（歷史局面數, 最近手數）；aggregator.py 等沒有這兩個參數的呼叫者使用正式的 8、4。"""
    hist, last = getattr(args, "hist", None), getattr(args, "last", None)
    return DEFAULTS["hist"] if hist is None else hist, DEFAULTS["last"] if last is None else last


def hd_opts(args):
    """讓子實驗的資料集參數；aggregator.py 等沒有這兩個參數的呼叫者都是關閉。"""
    return dict(hd_input=bool(getattr(args, "hd_input", False)), hd_fix=getattr(args, "hd_fix", None))


def mlp_drop_groups(hist, played):
    """MLP 可真正移除的平面群組；索引依目前 hist 配置動態計算。"""
    return {"lib": list(range(2 * hist, 2 * hist + 6)), "ones": [played + 2]}


def mlp_keep_planes(args, n_planes, played):
    """回傳 MLP 實際保留的平面；None 代表沿用舊版全部輸入。"""
    value = getattr(args, "mlp_drop", None)
    if not value:
        return None
    groups = mlp_drop_groups(layout(args)[0], played)
    names = [name.strip() for name in value.split(",") if name.strip()]
    invalid = sorted(set(names) - set(groups))
    if invalid:
        raise SystemExit(f"--mlp-drop 不支援：{','.join(invalid)}；可用值為 lib,ones")
    dropped = {p for name in names for p in groups[name]}
    return tuple(p for p in range(n_planes) if p not in dropped)


def move_feature_opts(args):
    """MLP 已移除的平面不做昂貴特徵計算；輸出形狀不變，模型仍使用相同 keep_planes。"""
    if getattr(args, "arch", "cnn") != "mlp":
        return {}
    names = {name.strip() for name in (getattr(args, "mlp_drop", None) or "").split(",") if name.strip()}
    return {"skip_lib": "lib" in names, "skip_ones": "ones" in names}


def apply_runtime_overrides(args):
    """套用記錄在專案輸出區的 run-specific 操作設定，不影響模型或資料語意。"""
    if args.cmd != "train" or not RUNTIME_OVERRIDES_PATH.exists():
        return
    all_overrides = json.loads(RUNTIME_OVERRIDES_PATH.read_text(encoding="utf-8"))
    override = all_overrides.get(args.run_name)
    if not override:
        return
    unknown = set(override) - {"pause"}
    if unknown:
        raise SystemExit(f"runtime override 不支援：{','.join(sorted(unknown))}")
    if "pause" in override:
        pause = float(override["pause"])
        if pause < 0:
            raise SystemExit("runtime override pause 必須大於等於 0")
        old_pause = args.pause
        args.pause = pause
        args.runtime_override_source = str(RUNTIME_OVERRIDES_PATH)
        print(f"執行加速：{args.run_name} 的 epoch 間等待由 {old_pause:g} 分改為 {pause:g} 分", flush=True)


def make_model(args):
    hist, last = layout(args)
    hd_input = hd_opts(args)["hd_input"]
    n_planes, played, phase = move_layout(hist, last, hd_input)
    if getattr(args, "arch", "cnn") == "mlp":
        keep_planes = mlp_keep_planes(args, n_planes, played)
        hidden = getattr(args, "mlp_hidden", None) or 256
        layers = getattr(args, "mlp_layers", None) or 2
        return MoveMLP(in_channels=n_planes, hidden=hidden, layers=layers, num_classes=NUM_CLASSES,
                       phase_plane=phase, keep_planes=keep_planes).to(DEVICE)
    global_planes = (played + 1, phase) if getattr(args, "late_global", False) else ()  # 執色、對局進度
    if hd_input:
        global_planes += (played + 4, played + 5)  # 讓先、讓子數（除以 9）
    scale = [255.0 if p == phase else 9.0 if p == played + 5 else 1.0 for p in global_planes]
    return MoveRankNet(in_channels=n_planes, num_channels=args.channels, num_blocks=args.blocks,
                       num_classes=NUM_CLASSES, played_plane=played, phase_plane=phase,
                       global_planes=global_planes, global_scale=scale) \
        .to(DEVICE).to(memory_format=torch.channels_last)


def to_input(x):
    x = x.to(DEVICE, non_blocking=True).float()
    if INPUT_MASK is not None:
        x = x * INPUT_MASK
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def move_accuracy(model, loader, amp):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        k = x.shape[1]
        x = to_input(x.flatten(0, 1))
        y = y.to(DEVICE).repeat_interleave(k)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x).float()
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    model.train()
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def early_stop_state(history):
    """回傳（val_loss 最低的 epoch、之後連續沒有改善的輪數）；由 history 推得，接續時不需另存狀態。"""
    if not history:
        return 0, 0
    losses = [h["val_loss"] for h in history]
    i = int(np.argmin(losses))
    return i + 1, len(losses) - 1 - i


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out = run_dir(args)
    meta = load_meta()
    fold = fold_assignment(meta)
    tr = meta[fold != args.val_fold]
    va = meta[fold == args.val_fold].sample(n=args.val_games, random_state=args.seed)
    if args.limit:
        tr = tr.sample(n=args.limit, random_state=args.seed)
    print(f"訓練 {len(tr):,} 盤（{tr.player_id.nunique():,} 位玩家），每盤抽 {args.k} 手；"
          f"驗證 {len(va):,} 盤", flush=True)

    loader_kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    feature_opts = move_feature_opts(args)
    train_loader = DataLoader(MoveTrainDataset(tr.gid, tr.rank_id, tr.color, args.k, *layout(args),
                                               **hd_opts(args), **feature_opts),
                              batch_size=args.games_per_batch, shuffle=True, drop_last=True,
                              prefetch_factor=4 if args.workers > 0 else None, **loader_kw)
    val_loader = DataLoader(MoveTrainDataset(va.gid, va.rank_id, va.color, args.k, *layout(args),
                                             **hd_opts(args), **feature_opts, fixed_seed=args.seed),
                            batch_size=args.games_per_batch, shuffle=False, **loader_kw)
    print(f"驗證每盤固定抽 {args.k} 手（seed {args.seed}），各 epoch 使用相同著手", flush=True)
    if any(feature_opts.values()):
        skipped = [name for name, active in (("氣", feature_opts.get("skip_lib")),
                                             ("全 1", feature_opts.get("skip_ones"))) if active]
        print(f"特徵加速：略過模型已移除的{'、'.join(skipped)}平面計算（保留輸入與標籤不變）", flush=True)

    model = make_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warm = max(1, int(args.warmup * total_steps))
    min_ratio = args.min_lr / args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else min_ratio + (1 - min_ratio) * 0.5
        * (1 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm))))
    start_epoch, best, history = 0, 0.0, []
    state_path = out / "last_state.pth"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)  # 自己產生的檔案，含 numpy 純量
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_epoch, best, history = st["epoch"], st["best"], st["history"]
        print(f"從 epoch {start_epoch} 接續", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1), encoding="utf-8")

    if args.arch == "mlp":
        n_planes, played, _ = move_layout(*layout(args), hd_opts(args)["hd_input"])
        keep_planes = mlp_keep_planes(args, n_planes, played)
        used_planes = len(keep_planes) if keep_planes is not None else n_planes
        shape = f"全連接 {used_planes} 張輸入、{args.mlp_layers or 2} 層 {args.mlp_hidden or 256}"
    else:
        shape = f"{args.blocks} 塊 {args.channels} 通道"
    print(f"參數量 {sum(p.numel() for p in model.parameters()):,}，{shape}，"
          f"batch {args.games_per_batch} 盤 x {args.k} 手，lr {args.lr}，min lr {args.min_lr}，"
          f"epochs {args.epochs}", flush=True)
    if args.patience < 0:
        raise SystemExit("--patience 不能是負數")
    if args.patience:
        print(f"早停：val_loss 連續 {args.patience} 輪沒有改善就停止；best_model.pth 依 {args.best_metric} 選取", flush=True)
    for epoch in range(start_epoch, args.epochs):
        if args.patience:  # 放在每輪開頭，接續已早停的訓練時也會直接結束
            best_ep, bad = early_stop_state(history)
            if bad >= args.patience:
                print(f"提早停止：val_loss 自 epoch {best_ep} 之後連續 {bad} 輪沒有改善"
                      f"（--patience {args.patience}），共訓練 {len(history)} 輪", flush=True)
                break
        t0 = time.time()
        loss_sum = correct = total = 0
        for step, (x, y) in enumerate(train_loader, 1):
            k = x.shape[1]
            x = x.flatten(0, 1).to(DEVICE, non_blocking=True)
            x = to_input(random_d4(x))
            y = y.to(DEVICE, non_blocking=True).repeat_interleave(k)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                outp = model(x)
            loss = F.cross_entropy(outp.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (outp.argmax(1) == y).sum().item()
            total += y.numel()
            if step % 500 == 0:
                el = time.time() - t0
                print(f"  ep{epoch + 1} {step}/{steps_per_epoch} loss {loss_sum / total:.4f} "
                      f"acc {100 * correct / total:.2f}% {el / 60:.1f} 分，"
                      f"本 epoch 預估 {el / step * steps_per_epoch / 60:.0f} 分", flush=True)
        val_loss, val_acc = move_accuracy(model, val_loader, args.amp)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / total, "train_acc": 100 * correct / total,
               "val_loss": val_loss, "val_move_acc": val_acc, "lr_end": float(opt.param_groups[0]["lr"]),
               "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / f"epoch_{epoch + 1}.pth")
        if args.best_metric == "loss":  # history 已含本輪，本輪 val_loss 是目前最低就存
            is_best = val_loss <= min(h["val_loss"] for h in history)
        else:
            is_best = val_acc > best
        best = max(best, val_acc)
        if is_best:
            torch.save(model.state_dict(), out / "best_model.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch + 1, "best": best, "history": history}, state_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if args.stop_at and epoch + 1 < args.epochs:  # 下一個 epoch（含休息）會超過指定時刻就在這裡停，之後用 --resume 接續
            h, m = map(int, args.stop_at.split(":"))
            now = time.localtime()
            left = (h * 60 + m) - (now.tm_hour * 60 + now.tm_min)
            if left < 0:  # 目標時刻在隔日，例如 18:00 設定 05:50
                left += 24 * 60
            if left < rec["minutes"] + args.pause:
                print(f"  提前停止：下一個 epoch 會超過 {args.stop_at}，已存檔，之後加 --resume 接續", flush=True)
                raise SystemExit(3)
        if args.pause > 0 and epoch + 1 < args.epochs:
            print(f"  降溫休息 {args.pause:g} 分鐘", flush=True)
            time.sleep(args.pause * 60)
    if history:
        best_ep, _ = early_stop_state(history)
        print(f"val_loss 最低在 epoch {best_ep}（{history[best_ep - 1]['val_loss']:.4f}，"
              f"逐手 accuracy {history[best_ep - 1]['val_move_acc']:.2f}%），共訓練 {len(history)} 輪", flush=True)
    print(f"完成，最佳逐手驗證 accuracy {best:.2f}%", flush=True)


@torch.no_grad()
def game_scores(model, dataset, workers, amp, games_per_batch=8):
    """每盤所有目標手的 log softmax 平均，回傳 (盤數, 10) 與每盤手數。"""
    model.eval()
    loader = DataLoader(dataset, batch_size=games_per_batch, shuffle=False, num_workers=workers,
                        pin_memory=True, collate_fn=collate_moves)
    sums = torch.zeros(len(dataset), NUM_CLASSES, dtype=torch.float64)
    counts = torch.zeros(len(dataset), dtype=torch.float64)
    for x, owner in loader:
        for a in range(0, len(x), 1024):
            xb = to_input(x[a:a + 1024])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lp = F.log_softmax(model(xb).float(), dim=1).double().cpu()
            ob = owner[a:a + 1024]
            sums.index_add_(0, ob, lp)
            counts.index_add_(0, ob, torch.ones(len(ob), dtype=torch.float64))
    return (sums / counts.clamp(min=1).unsqueeze(1)).numpy(), counts.numpy()


def cmd_logits(args):
    out = run_dir(args)
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    gids = np.unique(np.concatenate(q.gids.values))
    meta = load_meta().set_index("gid")
    model = make_model(args)
    model.load_state_dict(torch.load(out / args.ckpt, map_location="cpu"))
    t0 = time.time()
    colors = meta.loc[gids, "color"].values
    if args.opponent:
        colors = 1 - colors  # 改看對手下的手，以對手為視角
    ds = MoveEvalDataset(colors, gids=gids, stride=args.stride, hist=layout(args)[0], last=layout(args)[1],
                         **hd_opts(args), **move_feature_opts(args))
    z, n = game_scores(model, ds, args.workers, args.amp)
    tag = args.ckpt.replace(".pth", "") + (f"_s{args.stride}" if args.stride > 1 else "") \
        + ("_opp" if args.opponent else "")
    np.savez(out / f"val_game_logits_{tag}.npz", gids=gids, logits=z, n_moves=n)
    print(f"{len(gids):,} 盤、{int(n.sum()):,} 手，{time.time() - t0:.0f} 秒", flush=True)


def cmd_test_scores(args):
    """讀官方測試格式，輸出逐盤分數（所有目標手的平均 log 機率），供 make_submission.py 使用。"""
    model = make_model(args)
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cpu"))
    test, games = read_questions(args.questions)
    t0 = time.time()
    colors = games.color.values
    if args.opponent:
        colors = 1 - colors  # 改看對手下的手，以對手為視角（與 logits --opponent 相同）
    ds = MoveEvalDataset(colors, sgfs=games.sgf.values, stride=args.stride,
                         hist=layout(args)[0], last=layout(args)[1], **hd_opts(args), **move_feature_opts(args))
    z, n = game_scores(model, ds, args.workers, args.amp)
    save_test_scores(args.out, test, games, z, n_moves=n)
    print(f"{len(test)} 題、{len(games):,} 盤、{int(n.sum()):,} 手，{time.time() - t0:.0f} 秒，"
          f"寫出 {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "logits", "test-scores"):
        p = sub.add_parser(name)
        p.add_argument("--run-name", default="move")
        p.add_argument("--val-fold", type=int, default=0)
        p.add_argument("--workers", type=int, default=10)
        p.add_argument("--no-amp", dest="amp", action="store_false")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--blocks", type=int, default=8)
        p.add_argument("--channels", type=int, default=128)
        p.add_argument("--drop", default=None,
                       help=f"輸入消融：逗號分隔的平面群組 {','.join(drop_groups())}，或 min（= {DROP_MIN}）")
        p.add_argument("--hist", type=int, default=None, help="歷史局面數（預設 8）")
        p.add_argument("--last", type=int, default=None, help="最近幾手的位置平面數（預設 4）")
        p.add_argument("--late-global", dest="late_global", action="store_true", default=None,
                       help="執色與對局進度改成最後再進全連接層（晚期融合）")
        p.add_argument("--hd-input", dest="hd_input", action="store_true", default=None,
                       help="讓子實驗：讓先、讓子數以晚期融合進全連接層")
        p.add_argument("--hd-fix", dest="hd_fix", choices=["actual", "letter"], default=None,
                       help="讓子實驗：還原讓子棋（補讓子石、黑白對調）；值是 CSV color 欄位的慣例")
        p.add_argument("--arch", choices=["cnn", "mlp"], default=None,
                       help="cnn = 正式的殘差卷積網路；mlp = 攤平後全連接（沒有卷積；常數平面直接攤平輸入，"
                            "--late-global 的晚期融合不適用）")
        p.add_argument("--mlp-drop", dest="mlp_drop", default=None,
                       help="MLP 真正移除的輸入平面群組，逗號分隔：lib,ones")
        p.add_argument("--mlp-hidden", dest="mlp_hidden", type=int, default=None,
                       help="MLP 各隱藏層寬度（舊版預設 256）")
        p.add_argument("--mlp-layers", dest="mlp_layers", type=int, default=None,
                       help="MLP 隱藏層數（舊版預設 2）")
        if name == "train":
            p.add_argument("--epochs", type=int, default=3)
            p.add_argument("--k", type=int, default=8, help="每盤每個 epoch 抽幾手")
            p.add_argument("--games-per-batch", type=int, default=32)
            p.add_argument("--lr", type=float, default=1e-3)
            p.add_argument("--min-lr", dest="min_lr", type=float, default=0.0,
                           help="warmup 後 cosine 排程的最低 learning rate（預設 0）")
            p.add_argument("--wd", type=float, default=1e-4)
            p.add_argument("--warmup", type=float, default=0.03)
            p.add_argument("--val-games", type=int, default=4000)
            p.add_argument("--limit", type=int, default=0, help="只取部分訓練盤數（試跑用）")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--pause", type=float, default=0, help="每個 epoch 結束後休息幾分鐘（降溫）")
            p.add_argument("--stop-at", dest="stop_at", default=None,
                           help="HH:MM（當天）：下一個 epoch 預估會超過這個時刻就在 epoch 結束時停止（結束碼 3）")
            p.add_argument("--patience", type=int, default=0,
                           help="早停：val_loss 連續幾輪沒有改善就停止（0 = 不早停，跑滿 --epochs）")
            p.add_argument("--best-metric", dest="best_metric", choices=["acc", "loss"], default="acc",
                           help="best_model.pth 的選取依據：acc = 逐手驗證 accuracy 最高（舊行為），"
                                "loss = val_loss 最低（長輪數加早停時用）")
        if name == "logits":
            p.add_argument("--ckpt", default="best_model.pth")
        if name in ("logits", "test-scores"):
            p.add_argument("--opponent", action="store_true", help="改用對手下的手（以對手為視角）計算逐盤分數")
        if name in ("logits", "test-scores"):
            p.add_argument("--stride", type=int, default=1, help="每幾個目標手取一手（加速用）")
        if name == "test-scores":
            p.add_argument("--ckpt-path", required=True)
            p.add_argument("--questions", nargs="+", required=True)
            p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd != "train":  # 推論沿用訓練時的消融與平面配置設定（命令列沒給的才沿用）
        cfg = (RUNS_DIR / args.run_name / f"fold{args.val_fold}" if args.cmd == "logits"
               else Path(args.ckpt_path).parent) / "config.json"
        saved = json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}
        for key in ("drop", "hist", "last", "late_global", "hd_input", "hd_fix", "arch",
                    "mlp_drop", "mlp_hidden", "mlp_layers"):
            if getattr(args, key) is None:
                setattr(args, key, saved.get(key))
    for key, value in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    apply_runtime_overrides(args)
    if args.drop == "min":
        args.drop = DROP_MIN
    if args.arch != "mlp" and (args.mlp_drop or args.mlp_hidden is not None or args.mlp_layers is not None):
        raise SystemExit("--mlp-drop/--mlp-hidden/--mlp-layers 只能搭配 --arch mlp")
    if args.arch == "mlp":
        if args.mlp_hidden is not None and args.mlp_hidden <= 0:
            raise SystemExit("--mlp-hidden 必須大於 0")
        if args.mlp_layers is not None and args.mlp_layers <= 0:
            raise SystemExit("--mlp-layers 必須大於 0")
        n_planes, played, _ = move_layout(*layout(args), hd_opts(args)["hd_input"])
        mlp_keep_planes(args, n_planes, played)  # 先檢查群組名稱
    if args.cmd == "train":
        if args.lr <= 0:
            raise SystemExit("--lr 必須大於 0")
        if not 0 <= args.min_lr <= args.lr:
            raise SystemExit("--min-lr 必須介於 0 與 --lr 之間")
    if args.drop and args.hd_input:
        raise SystemExit("--drop 不能和 --hd-input 同時使用（輸入遮罩不含讓子平面）")
    planes = set_drop(args.drop, args.hist, args.last)
    if planes:
        print(f"輸入消融：{args.drop}，設為 0 的平面 {planes}", flush=True)
    if args.hd_input or args.hd_fix:
        print(f"讓子實驗：HD 輸入 {bool(args.hd_input)}，還原讓子棋 {args.hd_fix}", flush=True)
    if args.arch != "cnn":
        print(f"模型架構：{args.arch}", flush=True)
    if (args.hist, args.last, args.late_global) != (DEFAULTS["hist"], DEFAULTS["last"], DEFAULTS["late_global"]):
        n_planes = move_layout(args.hist, args.last)[0]
        print(f"平面配置：{args.hist} 個局面、最近 {args.last} 手，共 {n_planes} 張；晚期融合 {args.late_global}", flush=True)
    {"train": cmd_train, "logits": cmd_logits, "test-scores": cmd_test_scores}[args.cmd](args)


if __name__ == "__main__":
    main()
