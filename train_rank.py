"""棋力模型訓練、逐盤 logits 與測試推論（依玩家切分）。

--features official：官方 baseline 的 Windows 版重跑。與官方 notebook 相同：
  GoRankResNet（20 塊 256 通道）、最後 250 個盤面 500 通道、AdamW lr 1e-3、交叉熵、
  5 epochs、無 scheduler、依驗證 accuracy 選 best。
--features perspective：同上，只把輸入改成目標玩家視角加執色平面（501 通道）。
與官方不同（受硬體限制）：batch 128（官方 256）、bf16 自動混合精度、
訓練資料排除驗證折的玩家，選 checkpoint 用驗證折玩家的 2 萬盤。

用法：
  python train_rank.py train   --features perspective --val-fold 0
  python train_rank.py logits  --features perspective --val-fold 0   # 驗證折題目的逐盤 logits
  python train_rank.py predict --features perspective --ckpt-path X.pth --questions A.csv B.csv --out Y.csv
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import LEVELS, NUM_CLASSES, RUNS_DIR
from src.data import IN_CHANNELS, RankDataset, SgfDataset, load_meta, read_questions, save_test_scores
from src.metric import aggregate, decide_argmax, decide_expected, softmax
from src.models import GoRankResNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_NAMES = {"official": "baseline_official", "perspective": "perspective"}


def run_dir(args):
    d = RUNS_DIR / (args.run_name or RUN_NAMES[args.features]) / f"fold{args.val_fold}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fold_assignment(meta):
    folds = pd.read_csv(RUNS_DIR / "split" / "folds.csv", index_col=0)["fold"]
    return meta["player_id"].map(folds).values


def make_model(features):
    return GoRankResNet(in_channels=IN_CHANNELS[features], num_classes=NUM_CLASSES) \
        .to(DEVICE).to(memory_format=torch.channels_last)


def forward(model, x, amp):
    x = x.to(DEVICE, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        return model(x)


@torch.no_grad()
def game_accuracy(model, loader, amp):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y, _ in loader:
        out = forward(model, x, amp).float()
        y = y.to(DEVICE)
        loss_sum += torch.nn.functional.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    model.train()
    return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out = run_dir(args)
    meta = load_meta()
    fold = fold_assignment(meta)
    tr = meta[fold != args.val_fold]
    va = meta[fold == args.val_fold].sample(n=min(args.val_games, int((fold == args.val_fold).sum())),
                                            random_state=args.seed)
    if args.limit:
        tr = tr.sample(n=args.limit, random_state=args.seed)
    print(f"訓練 {len(tr):,} 盤（{tr.player_id.nunique():,} 位玩家），驗證 {len(va):,} 盤", flush=True)

    train_loader = DataLoader(RankDataset(tr.gid, tr.rank_id, tr.color, args.features),
                              batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, persistent_workers=args.workers > 0, drop_last=True,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(RankDataset(va.gid, va.rank_id, va.color, args.features), batch_size=256,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0)

    model = make_model(args.features)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = torch.nn.CrossEntropyLoss()
    steps_per_epoch = len(train_loader)
    sched = None
    if args.sched == "cosine":
        # 前 warmup 比例的步數線性升溫，之後 cosine 降到 0（以 step 為單位）
        total_steps = args.epochs * steps_per_epoch
        warm = max(1, int(args.warmup * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm
            else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm))))
    start_epoch, best, history = 0, 0.0, []
    state_path = out / "last_state.pth"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)  # 自己產生的檔案，含 numpy 純量
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if sched is not None and "sched" in st:
            sched.load_state_dict(st["sched"])
        start_epoch, best, history = st["epoch"], st["best"], st["history"]
        print(f"從 epoch {start_epoch} 接續", flush=True)

    print(f"特徵 {args.features}，參數量 {sum(p.numel() for p in model.parameters()):,}，"
          f"batch {args.batch}，lr {args.lr}，sched {args.sched}，d4 增強 {args.aug_d4}，"
          f"epochs {args.epochs}，amp {args.amp}", flush=True)
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        loss_sum = correct = total = 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            y = y.to(DEVICE, non_blocking=True)
            x = x.to(DEVICE, non_blocking=True)
            if args.aug_d4:
                x = random_d4(x)
            outp = forward(model, x, args.amp)
            loss = crit(outp.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += loss.item() * y.numel()
            correct += (outp.argmax(1) == y).sum().item()
            total += y.numel()
            if step % 500 == 0:
                el = time.time() - t0
                print(f"  ep{epoch + 1} {step}/{steps_per_epoch} loss {loss_sum / total:.4f} "
                      f"acc {100 * correct / total:.2f}% {el / 60:.1f} 分，"
                      f"本 epoch 預估 {el / step * steps_per_epoch / 60:.0f} 分", flush=True)
        val_loss, val_acc = game_accuracy(model, val_loader, args.amp)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / total, "train_acc": 100 * correct / total,
               "val_loss": val_loss, "val_acc": val_acc, "lr_end": float(opt.param_groups[0]["lr"]),
               "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save(model.state_dict(), out / f"epoch_{epoch + 1}.pth")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), out / "best_model.pth")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "best": best, "history": history,
                    **({"sched": sched.state_dict()} if sched is not None else {})}, state_path)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if args.pause > 0 and epoch + 1 < args.epochs:
            print(f"  降溫休息 {args.pause:g} 分鐘", flush=True)
            time.sleep(args.pause * 60)
    print(f"完成，最佳驗證 accuracy {best:.2f}%", flush=True)


def load_model(path, features):
    model = make_model(features)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def d4_views(x):
    """棋盤的 8 種對稱（4 種旋轉 × 是否左右翻轉），x 形狀 (B, C, 19, 19)。"""
    for k in range(4):
        r = torch.rot90(x, k, dims=(2, 3))
        yield r
        yield torch.flip(r, dims=(3,))


def random_d4(x):
    """訓練時增強：每個樣本各自隨機套用 8 種對稱之一。"""
    sym = torch.randint(0, 8, (x.size(0),), device=x.device)
    out = x.clone()
    for g, v in enumerate(d4_views(x)):
        m = sym == g
        if m.any():
            out[m] = v[m]
    return out


@torch.no_grad()
def logits_for(model, dataset, workers, amp, tta=False):
    """tta=True 時對 8 種對稱各推論一次，取 logits 平均。"""
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=workers, pin_memory=True)
    outs = []
    for batch in loader:
        x = batch[0].to(DEVICE, non_blocking=True)
        if tta:
            out = sum(forward(model, v, amp).float() for v in d4_views(x)) / 8
        else:
            out = forward(model, x, amp).float()
        outs.append(out.cpu().numpy())
    return np.concatenate(outs)


def cmd_logits(args):
    out = run_dir(args)
    q = pd.read_pickle(RUNS_DIR / "split" / f"val_fold{args.val_fold}_questions.pkl")
    gids = np.unique(np.concatenate(q.gids.values))
    meta = load_meta().set_index("gid")
    model = load_model(out / args.ckpt, args.features)
    t0 = time.time()
    ds = RankDataset(gids, meta.loc[gids, "rank_id"].values, meta.loc[gids, "color"].values,
                     args.features)
    z = logits_for(model, ds, args.workers, args.amp, args.tta)
    suffix = "_tta8" if args.tta else ""
    np.savez(out / f"val_game_logits_{args.ckpt.replace('.pth', '')}{suffix}.npz", gids=gids, logits=z)
    print(f"{len(gids):,} 盤 logits，{time.time() - t0:.0f} 秒", flush=True)


def cmd_test_scores(args):
    """讀官方測試格式，輸出逐盤 logits（供 make_submission.py 合併多個模型）。"""
    model = load_model(args.ckpt_path, args.features)
    test, games = read_questions(args.questions)
    t0 = time.time()
    z = logits_for(model, SgfDataset(games.sgf, games.color, args.features), args.workers, args.amp, args.tta)
    save_test_scores(args.out, test, games, z)
    print(f"{len(test)} 題、{len(games):,} 盤，{time.time() - t0:.0f} 秒，寫出 {args.out}", flush=True)


def cmd_predict(args):
    """讀官方測試格式（可一次給多個檔），輸出 submission（question_id, pred_rank）。"""
    model = load_model(args.ckpt_path, args.features)
    test, games = read_questions(args.questions)
    z = logits_for(model, SgfDataset(games.sgf, games.color, args.features), args.workers, args.amp, args.tta)
    owner = games.question_id.map({q: i for i, q in enumerate(test.question_id)}).values
    calib = None
    if args.calib:
        with open(args.calib, encoding="utf-8") as fh:
            calib = {int(k): np.array(v) for k, v in json.load(fh).items()}
    preds = []
    for i in range(len(test)):
        zi = z[owner == i]
        if len(zi) == 0:
            preds.append(LEVELS[0])
            continue
        if calib is None:
            # 官方做法：各盤 softmax 平均後 argmax
            preds.append(LEVELS[int(decide_argmax(aggregate(zi, "mean_prob")))])
        else:
            # 平均 log 機率 → 依盤數套用校準 → 期望分數決策
            n = min(calib, key=lambda k: abs(k - len(zi)))
            lp = np.log(softmax(zi.astype(np.float64)) + 1e-12).mean(0)
            preds.append(LEVELS[int(decide_expected(softmax(calib[n][0] * lp + calib[n][1:])))])
    sub = pd.DataFrame({"question_id": test["question_id"], "pred_rank": preds})
    assert sub.question_id.is_unique and sub.pred_rank.isin(LEVELS).all()
    sub.to_csv(args.out, index=False)
    print(f"寫出 {args.out}（{len(sub)} 列）", sub.pred_rank.value_counts().to_dict(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "logits", "predict", "test-scores"):
        p = sub.add_parser(name)
        p.add_argument("--features", choices=list(IN_CHANNELS), default="official")
        p.add_argument("--run-name", default=None, help="預設依 features：baseline_official / perspective")
        p.add_argument("--val-fold", type=int, default=0)
        p.add_argument("--workers", type=int, default=10)
        p.add_argument("--no-amp", dest="amp", action="store_false")
        p.add_argument("--seed", type=int, default=42)
        if name == "train":
            p.add_argument("--epochs", type=int, default=5)
            p.add_argument("--batch", type=int, default=128)
            p.add_argument("--lr", type=float, default=1e-3)
            p.add_argument("--val-games", type=int, default=20000)
            p.add_argument("--limit", type=int, default=0, help="只取部分訓練盤數（試跑用）")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--pause", type=float, default=0, help="每個 epoch 結束後休息幾分鐘（降溫）")
            p.add_argument("--sched", choices=["none", "cosine"], default="none",
                           help="none 同官方（固定學習率）；cosine 為 warmup 後 cosine 降到 0")
            p.add_argument("--warmup", type=float, default=0.03, help="cosine 的 warmup 步數比例")
            p.add_argument("--aug-d4", action="store_true", help="訓練時每個樣本隨機套用 8 種對稱之一")
        if name in ("logits", "predict", "test-scores"):
            p.add_argument("--tta", action="store_true", help="8 向對稱 TTA，logits 取平均")
        if name == "logits":
            p.add_argument("--ckpt", default="best_model.pth")
        if name in ("predict", "test-scores"):
            p.add_argument("--ckpt-path", required=True)
            p.add_argument("--questions", nargs="+", required=True)
            p.add_argument("--out", required=True)
        if name == "predict":
            p.add_argument("--calib", default=None,
                           help="eval_questions.py 輸出的校準 json；給定時改用校準 + 期望分數決策")
    args = ap.parse_args()
    {"train": cmd_train, "logits": cmd_logits, "predict": cmd_predict,
     "test-scores": cmd_test_scores}[args.cmd](args)


if __name__ == "__main__":
    main()
