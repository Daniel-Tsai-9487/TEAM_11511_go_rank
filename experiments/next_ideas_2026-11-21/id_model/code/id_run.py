# -*- coding: utf-8 -*-
"""玩家辨認模型伺服器任務總控：預檢 -> 冒煙測試 -> 速度量測 -> 訓練 -> 校準與推論 -> 打包。可中斷接續（完成的階段與分片跳過）。

用法（由 run_server.bat 呼叫）：python code\\id_run.py [--status] [--pack-only] [--smoke-only]
設定用環境變數（見 README_伺服器.md）：HOURS、EPOCHS、BATCH、LAYERS、DMODEL、HEADS、LR、EVAL_MIN、DEVICE、SKIP_SMOKE、SMOKE_ONLY、INFER_SHARD、MIN_GPU_GB、NGRAM、NG_BUCKETS、NG_DIM。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import id_common as C  # noqa: E402
import id_infer as I  # noqa: E402
import id_train as TR  # noqa: E402

RUN = C.RUN
STAGES = RUN / "stages"


def env(name, default, cast=str):
    v = os.environ.get(name, "")
    return cast(v) if v.strip() else default


def stage_done(name):
    return (STAGES / f"{name}.done").exists()


def mark_done(name, info=None):
    STAGES.mkdir(parents=True, exist_ok=True)
    C.jdump(dict(stage=name, time=C.now(), info=info or {}), STAGES / f"{name}.done")


def md5(path, limit=None):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_cfg():
    cfg = dict(C.DEFAULT_CFG)
    cfg.update(layers=env("LAYERS", cfg["layers"], int), d=env("DMODEL", cfg["d"], int), heads=env("HEADS", cfg["heads"], int),
               batch=env("BATCH", cfg["batch"], int), lr=env("LR", cfg["lr"], float), drop=env("DROP", cfg["drop"], float),
               wd=env("WD", cfg["wd"], float), p_sym=env("P_SYM", cfg["p_sym"], float), p_solo=env("P_SOLO", cfg["p_solo"], float),
               ng=env("NGRAM", cfg["ng"], int), ng_buckets=env("NG_BUCKETS", cfg["ng_buckets"], int), ng_dim=env("NG_DIM", cfg["ng_dim"], int))
    return cfg


# ----------------------------------------------------------------------------------------------------------------------
def preflight(log, device):
    log("=== 階段 0：預檢 ===")
    man = json.loads((C.BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in man["files"].items():
        f = C.DATA / name
        assert f.exists(), f"缺少資料檔 {f}"
        assert f.stat().st_size == meta["size"], f"{name} 大小不符：{f.stat().st_size} != {meta['size']}（傳輸不完整？）"
        if "md5" in meta:
            assert md5(f) == meta["md5"], f"{name} md5 不符"
    log(f"資料檔 {len(man['files'])} 個，大小與 md5 核對通過；建立於 {man.get('created')}")
    info = C.system_info()
    log(f"環境：{info}")
    assert torch.cuda.is_available() or device == "cpu", "找不到 CUDA 顯示卡（torch 不是 CUDA 版？請看 setup_env.bat）"
    if device != "cpu":
        free, total = torch.cuda.mem_get_info()
        need = env("MIN_GPU_GB", 12.0, float)
        log(f"顯示卡空閒記憶體 {free / 2 ** 30:.1f} / {total / 2 ** 30:.1f} GB")
        assert free / 2 ** 30 >= need, f"顯示卡空閒記憶體不足 {need} GB（先用 nvidia-smi 看是否被佔用；或 set MIN_GPU_GB=8 並降低 BATCH）"
    du = shutil.disk_usage(C.BUNDLE)
    log(f"磁碟空閒 {du.free / 2 ** 30:.0f} GB")
    assert du.free / 2 ** 30 > 8, "磁碟空間不足 8 GB"
    return man


# ----------------------------------------------------------------------------------------------------------------------
def post_train(model_pt, G, g, p, hold_rows, val_rows, Gt, tmeta, out_root, device, log, shard, symt, rank_onehot, gid_of=None):
    """校準 -> 推論驗證題棋局與測試題棋局 -> 合併 -> 檢查。回傳摘要文字。"""
    out_root = Path(out_root)
    player = g["player_idx"].astype(np.int64)
    rank = g["rank_id"].astype(np.int64)
    nplayers = int(p["player_rank"].shape[0])
    model, cfg, ck = I.load_model(model_pt, nplayers, device)
    log(f"載入 {Path(model_pt).name}（EMA 權重；訓練步 {ck.get('state', {}).get('step')}）")
    cal_path = out_root / "calib.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        log(f"沿用已存的校準：視角 {cal['view']}、溫度 solo {cal['tau_solo']}、full {cal['tau_full']}")
    else:
        log("校準（留出集：選視角、擬合溫度、pmax 可靠度）")
        cal = I.calibrate(model, G, hold_rows, player, rank, rank_onehot, symt, log)
        C.jdump(cal, cal_path)
    I.selfcheck_postprocess(device, log)
    inf = out_root / "infer"
    # 驗證題棋局
    tc_v = g["color"][val_rows].astype(np.int64)
    tmask_v = player[val_rows]
    log(f"推論驗證題棋局 {len(val_rows):,} 盤（兩方各算一次後驗；T 的 logit 遮掉）")
    I.infer_set(model, G, val_rows, tc_v, tmask_v, cal, rank_onehot, symt, inf, "val", shard, log, with_true=True)
    res_dir = out_root / "result"
    res_dir.mkdir(parents=True, exist_ok=True)
    zv = I.merge_shards(inf, "val", res_dir / "id_val.npz", extra=dict(gid=(val_rows if gid_of is None else gid_of[val_rows]).astype(np.int64), tidx=tmask_v.astype(np.int32),
                                                                        tcolor=tc_v.astype(np.int8)))
    I.check_result(res_dir / "id_val.npz", tidx=tmask_v, log=log, is_val=True)
    # 測試題
    n_t = Gt.n
    tr = np.arange(n_t)
    tc_t = Gt.tc.cpu().numpy()
    log(f"推論測試題棋局 {n_t:,} 盤")
    I.infer_set(model, Gt, tr, tc_t, np.full(n_t, -1), cal, rank_onehot, symt, inf, "test", shard, log, with_true=False)
    zt = I.merge_shards(inf, "test", res_dir / "id_test.npz", extra=dict(question_id=tmeta["question_id"], game_index=tmeta["game_index"],
                                                                          tcolor=tc_t.astype(np.int8)))
    I.check_result(res_dir / "id_test.npz", log=log, is_val=False)
    # 報告
    L = ["玩家辨認模型 推論摘要", f"模型：{Path(model_pt).name}；視角 {cal['view']}；溫度 solo {cal['tau_solo']}、full {cal['tau_full']}", ""]
    L += ["留出集（校準用）結果："] + ["  " + s for s in cal["report"]] + [""] + cal["reliability"] + [""]
    for mode in I.MODES:
        L.append(f"[{mode}] 驗證題棋局（{len(val_rows):,} 盤，T 未被訓練過這些盤）：")
        rk = zv[f"tgt_{mode}_rktrue"]
        L.append(f"  目標方未遮罩時 T 的名次：top-1 {np.mean(rk <= 1):.4f}、top-5 {np.mean(rk <= 5):.4f}、top-20 {np.mean(rk <= 20):.4f}（T 在庫內，其他盤在訓練集；這是 A 世界辨認率）")
        for side in I.SIDES:
            pm = zv[f"{side}_{mode}_pmax"]
            pt = zt[f"{side}_{mode}_pmax"]
            L.append(f"  {side} 方 pmax（遮罩 T 後）：驗證題 平均 {pm.mean():.4f}、分位 50/90/99 = {np.quantile(pm, .5):.3f}/{np.quantile(pm, .9):.3f}/{np.quantile(pm, .99):.3f}、"
                     f">=0.5 {np.mean(pm >= .5):.4f}、>=0.9 {np.mean(pm >= .9):.4f}；測試題 平均 {pt.mean():.4f}、分位 50/90/99 = {np.quantile(pt, .5):.3f}/{np.quantile(pt, .9):.3f}/{np.quantile(pt, .99):.3f}、"
                     f">=0.5 {np.mean(pt >= .5):.4f}、>=0.9 {np.mean(pt >= .9):.4f}")
    txt = "\n".join(L) + "\n"
    C.atomic_write_text(res_dir / "eval_final.txt", txt)
    log("推論完成：" + str(res_dir))
    return txt


# ----------------------------------------------------------------------------------------------------------------------
def smoke(device, log):
    """冒煙測試：5,000 盤訓練（小模型、先 20 步、中斷後接續到 40 步）、留出集 500 盤校準、推論驗證題 200 盤與測試題 50 盤，檢查輸出與 T 遮罩。"""
    log("=== 階段 1：冒煙測試（小模型；只驗證流程與輸出格式）===")
    sm = RUN / "smoke"
    if sm.exists():
        shutil.rmtree(sm)
    import id_unittest
    id_unittest.main()  # n-gram 分支的單元測試（對稱不變性、aug 與 solo 的關閉規則、solo 時與另一方落子無關）
    log("單元測試通過：n-gram 分支（正規化族對稱不變、aug 關閉原始族、solo 與另一方落子無關）")
    g_all, p = C.load_games_meta()
    rng = np.random.default_rng(1)
    tr_all, _ = C.pools(g_all)
    usable = (g_all["hd"] <= 1) & (g_all["bad"] == 0)
    tr_rows = np.sort(rng.choice(tr_all, 5000, replace=False))
    hd_rows = np.sort(rng.choice(np.setdiff1d(tr_all, tr_rows), 500, replace=False))
    val_all = np.flatnonzero(g_all["qgame"] & usable)
    val_rows = np.sort(rng.choice(val_all, 200, replace=False))
    rows = np.concatenate([tr_rows, hd_rows, val_rows])
    G = C.load_main_set(device, rows=rows)
    g = {k: v[rows] for k, v in g_all.items()}
    g["holdout"] = np.zeros(len(rows), bool)
    g["holdout"][5000:5500] = True
    cfg = dict(C.DEFAULT_CFG)
    cfg.update(layers=2, d=128, heads=4, batch=64, warmup=5, ema=0.9, p_sym=0.5, ng_buckets=1 << 16, ng_dim=16)
    nplayers = int(p["player_rank"].shape[0])
    rank_onehot = torch.zeros(nplayers, 10, device=device)
    rank_onehot[torch.arange(nplayers), torch.as_tensor(p["player_rank"], dtype=torch.long)] = 1.0
    symt = C.make_symt().to(device)
    t0 = time.time()
    TR.train(cfg, G, g, p, sm / "train", hours=1.0, epochs=100, log=log, device=device, max_steps=20)
    TR.train(cfg, G, g, p, sm / "train", hours=1.0, epochs=100, log=log, device=device, max_steps=40)  # 從 last.pt 接續
    assert json.loads(json.dumps(1)) == 1
    ck = torch.load(sm / "train" / "last.pt", map_location="cpu", weights_only=False)
    assert ck["state"]["step"] == 40, f"接續後的步數應為 40，實際 {ck['state']['step']}"
    log(f"冒煙：訓練 40 步（含中斷接續）完成，用時 {time.time() - t0:.0f} 秒")
    Gt, tmeta = C.load_test_set(device)
    ntest = 50
    Gt_s = C.GameSet(Gt.mv[:ntest].cpu().numpy(), Gt.co[:ntest].cpu().numpy(), Gt.tc[:ntest].cpu().numpy(), device)
    tm_s = dict(question_id=tmeta["question_id"][:ntest], game_index=tmeta["game_index"][:ntest])
    hold_rows = np.flatnonzero(g["holdout"])
    vrows_local = np.arange(5500, 5700)
    # 驗證題的 gid 與玩家以原始資料為準（G 的列號與 val_rows 順序一致）
    txt = post_train(sm / "train" / "final.pt", G, g, p, hold_rows, vrows_local, Gt_s, tm_s, sm, device, log, shard=128, symt=symt, rank_onehot=rank_onehot, gid_of=rows)
    z = np.load(sm / "result" / "id_val.npz")
    assert len(z["gid"]) == 200 and len(np.load(sm / "result" / "id_test.npz")["question_id"]) == ntest
    log("[冒煙測試通過] 訓練（含接續）、校準、推論、合併、輸出檢查（含 T 遮罩）皆正常")
    return dict(seconds=time.time() - t0)


# ----------------------------------------------------------------------------------------------------------------------
def bench(cfg, G, g, p, device, log):
    """量測訓練與推論速度（真實配置、真實資料），OOM 時自動把 batch 減半。"""
    log("=== 階段 2：速度量測 ===")
    train_rows, hold_rows = C.pools(g)
    nplayers = int(p["player_rank"].shape[0])
    symt = C.make_symt().to(device)
    player_t = torch.as_tensor(g["player_idx"].astype(np.int64), device=device)
    rank_t = torch.as_tensor(g["rank_id"].astype(np.int64), device=device)
    rank_onehot = torch.zeros(nplayers, 10, device=device)
    rank_onehot[torch.arange(nplayers), torch.as_tensor(p["player_rank"], dtype=torch.long)] = 1.0
    cfg = dict(cfg)
    while True:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = C.build_model(nplayers, cfg, device)
            opt = TR.make_optimizer(model, cfg)
            gen = torch.Generator(device=device)
            gen.manual_seed(0)
            tr_t = torch.as_tensor(train_rows, device=device)
            n_steps, warm = 30, 8
            for i in range(n_steps):
                if i == warm:
                    torch.cuda.synchronize()
                    t0 = time.time()
                rows = tr_t[torch.randint(len(tr_t), (cfg["batch"],), device=device, generator=gen)]
                tok, flag, colr, keyok, aug, solo, yp, yr, ng = C.make_train_batch(G, rows, player_t, rank_t, cfg, symt, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, rk = model(tok, flag, colr, keyok, aug, solo, ng)
                loss = torch.nn.functional.cross_entropy(lg.float(), yp, label_smoothing=0.05) + 0.3 * torch.nn.functional.cross_entropy(rk.float(), yr)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = time.time() - t0
            break
        except torch.cuda.OutOfMemoryError:
            del_ = cfg["batch"]
            cfg["batch"] //= 2
            log(f"顯示卡記憶體不足，batch {del_} -> {cfg['batch']}")
            assert cfg["batch"] >= 32, "batch 降到 32 仍不夠，請確認顯示卡"
            model = opt = None
    sps = (n_steps - warm) * cfg["batch"] / dt
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    model.eval()
    sub = hold_rows[:4096]
    side = g["color"][sub].astype(np.int64)
    torch.cuda.synchronize()
    t1 = time.time()
    cnt = 0
    for s, lg, rk in C.iter_logits(model, G, sub, side, True, "id", symt, 512):
        cnt += len(lg)
    torch.cuda.synchronize()
    fps = cnt / (time.time() - t1)
    hours, epochs = env("HOURS", 14.0, float), env("EPOCHS", 100, int)
    spe = len(train_rows) // cfg["batch"]
    est_h = min(hours, epochs * spe * cfg["batch"] / sps / 3600)
    info = dict(train_samples_per_s=sps, infer_forward_per_s=fps, peak_gpu_gb=mem, batch=cfg["batch"], n_train=len(train_rows),
                epoch_minutes=len(train_rows) / sps / 60, est_train_hours=est_h, params_m=C.count_params(model) / 1e6, cfg=cfg)
    log(f"速度：訓練 {sps:,.0f} 樣本/秒（batch {cfg['batch']}、峰值顯示卡 {mem:.1f} GB、每輪 {info['epoch_minutes']:.1f} 分鐘）；"
        f"推論前向 {fps:,.0f} 盤/秒（未含未訓練的未預熱誤差）；預估訓練 {est_h:.1f} 小時（HOURS {hours}、EPOCHS {epochs} 兩者取先到）")
    # 推論量：驗證題棋局 + 測試題；兩方 x 兩模式 x 視角數（id+tta7 = 8）
    n_inf = int((g["qgame"] & (g["hd"] <= 1)).sum()) + 10000
    est_inf = n_inf * 2 * 2 * 8 / fps / 3600
    info["est_infer_hours_id+tta7"] = est_inf
    log(f"推論預估：{n_inf:,} 盤 x 2 方 x 2 模式 x 8 視角 = {n_inf * 32:,} 次前向，約 {est_inf:.2f} 小時（視角選 id 時約 1/8）")
    C.jdump(info, RUN / "bench.json")
    del model, opt
    return info


# ----------------------------------------------------------------------------------------------------------------------
def pack(log):
    out = C.BUNDLE / "id_model_result.zip"
    tmp = str(out) + ".tmp"
    files = []
    for pat in ("result/*", "train/train_log.csv", "train/eval_log.csv", "train/final.pt", "train/best.pt", "calib.json", "eval_1h.txt", "run.log",
                "train.log", "bench.json", "stages/*.done", "smoke/result/eval_final.txt"):
        files += [f for f in RUN.glob(pat) if f.is_file()]
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, str(Path("id_model_result") / f.relative_to(RUN)))
    os.replace(tmp, out)
    log(f"已打包 {out}（{out.stat().st_size / 1e6:.0f} MB，{len(files)} 個檔案）")


def status():
    print("=== 玩家辨認模型 進度 ===")
    for st in ("preflight", "smoke", "bench", "train", "infer"):
        print(f"  階段 {st}：{'完成' if stage_done(st) else '未完成'}")
    for name in ("bench.json",):
        f = RUN / name
        if f.exists():
            b = json.loads(f.read_text(encoding="utf-8"))
            print(f"  速度：訓練 {b['train_samples_per_s']:,.0f} 樣本/秒；推論 {b['infer_forward_per_s']:,.0f} 盤/秒；預估訓練 {b['est_train_hours']:.1f} 小時；batch {b['batch']}")
    tl = RUN / "train" / "train_log.csv"
    if tl.exists():
        lines = tl.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) > 1:
            print("  訓練最新一列（time,step,epoch,progress,elapsed_h,lr,loss_player,loss_rank,acc_train,samples_per_s,gpu_gb）：")
            print("   ", lines[-1])
    ev = RUN / "train" / "eval_log.csv"
    if ev.exists():
        lines = ev.read_text(encoding="utf-8").strip().splitlines()
        print("  留出集評估（time,step,elapsed_h,solo_top1,solo_top5,solo_top20,solo_nll,full_top1,...）最近 3 次：")
        for l in lines[-3:]:
            print("   ", l)
    f = RUN / "eval_1h.txt"
    if f.exists():
        print("  --- eval_1h.txt ---")
        print(f.read_text(encoding="utf-8"))
    inf = RUN / "infer"
    if inf.exists():
        print(f"  推論分片：val {len(list(inf.glob('val_?????.npz')))}、test {len(list(inf.glob('test_?????.npz')))}")
    f = RUN / "result" / "eval_final.txt"
    if f.exists():
        print("  --- eval_final.txt（前 12 行）---")
        print("\n".join(f.read_text(encoding="utf-8").splitlines()[:12]))
    lg = RUN / "run.log"
    if lg.exists():
        print("  --- run.log 最後 8 行 ---")
        for l in lg.read_text(encoding="utf-8").splitlines()[-8:]:
            print("   ", l)


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--pack-only", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.status:
        status()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    log = C.Log(RUN / "run.log")
    if args.pack_only:
        pack(log)
        return
    device = env("DEVICE", "cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not stage_done("preflight"):
        man = preflight(log, device)
        mark_done("preflight")
    else:
        log("預檢已完成，略過")
    if not stage_done("smoke") and not env("SKIP_SMOKE", "", str):
        info = smoke(device, log)
        mark_done("smoke", info)
    if args.smoke_only or env("SMOKE_ONLY", "", str):
        log("SMOKE_ONLY：冒煙測試後結束")
        return

    g, p = C.load_games_meta()
    cfg = get_cfg()
    t0 = time.time()
    G = C.load_main_set(device)
    log(f"棋譜載入顯示卡：{G.n:,} 盤、{G.mv.numel() * 2 / 2 ** 30:.2f} GB（{time.time() - t0:.0f} 秒）")
    nplayers = int(p["player_rank"].shape[0])
    if not stage_done("bench"):
        info = bench(cfg, G, g, p, device, log)
        cfg["batch"] = info["batch"]
        mark_done("bench", info)
    else:
        cfg["batch"] = json.loads((STAGES / "bench.done").read_text(encoding="utf-8"))["info"]["batch"]
    C.jdump(cfg, RUN / "cfg.json")
    if env("BENCH_ONLY", "", str):
        log("BENCH_ONLY：速度量測後結束")
        return

    tdir = RUN / "train"
    if not stage_done("train"):
        log("=== 階段 3：訓練 ===")
        hours, epochs = env("HOURS", 14.0, float), env("EPOCHS", 100, int)
        out = TR.train(cfg, G, g, p, tdir, hours, epochs, C.Log(RUN / "train.log"), device, eval_min=env("EVAL_MIN", 60, int),
                       eval1h_path=RUN / "eval_1h.txt")
        if out["stopped"]:
            log("訓練因 STOP 或錯誤而中止；排除後重新執行 run_server.bat 會接續")
            return
        mark_done("train", out)
    else:
        log("訓練已完成，略過")

    if env("TRAIN_ONLY", "", str):
        log("TRAIN_ONLY：訓練後結束（略過推論）")
        return
    if not stage_done("infer"):
        log("=== 階段 4：選模型、校準與推論 ===")
        symt = C.make_symt().to(device)
        rank_onehot = torch.zeros(nplayers, 10, device=device)
        rank_onehot[torch.arange(nplayers), torch.as_tensor(p["player_rank"], dtype=torch.long)] = 1.0
        _, hold_rows = C.pools(g)
        player = g["player_idx"].astype(np.int64)
        rank = g["rank_id"].astype(np.int64)
        # 在 final.pt 與 best.pt 之間挑留出集 NLL 較低者
        pick, scores = None, {}
        for nm in ("final", "best"):
            f = tdir / f"{nm}.pt"
            if f.exists():
                m, _, _ = I.load_model(f, nplayers, device)
                r = C.holdout_eval(m, G, hold_rows, player, rank, rank_onehot, symt, True, "id", taus=[1.0])
                scores[nm] = float(r["nll"][0])
                del m
        pick = min(scores, key=scores.get)
        log(f"留出集 NLL（solo、id 視角）：{scores}；採用 {pick}.pt")
        C.jdump(dict(scores=scores, pick=pick), RUN / "model_used.json")
        val_rows = np.flatnonzero(g["qgame"] & (g["hd"] <= 1) & (g["bad"] == 0))
        Gt, tmeta = C.load_test_set(device)
        post_train(tdir / f"{pick}.pt", G, g, p, hold_rows, val_rows, Gt, dict(question_id=tmeta["question_id"], game_index=tmeta["game_index"]),
                   RUN, device, log, env("INFER_SHARD", 8192, int), symt, rank_onehot)
        mark_done("infer")
    else:
        log("推論已完成，略過")
    pack(log)
    log("全部完成。把 id_model_result.zip 傳回即可。")


if __name__ == "__main__":
    main()
