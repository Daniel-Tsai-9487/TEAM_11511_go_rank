# -*- coding: utf-8 -*-
"""玩家辨認模型：校準（視角與溫度）、對驗證題棋局與測試題棋局推論、合併、自我檢查。

每盤、每一方（tgt = 目標方 T、opp = 對手方 O）、每種模式（solo、full）輸出（見 README）：
  top_id (n, 64) int16、top_p (n, 64) float16、rdist (n, 10) 完整後驗依庫中已知等級加權的等級分布、ent（nats）、pmax、mass（前 64 名機率和）、rankhead (n, 10)；
  tgt 另有 ptrue、rktrue（驗證題才有，未遮罩時 T 的機率與名次）。
驗證題：兩方的後驗都把該題目標玩家 T 的 logit 遮成 -inf 再 softmax（模擬測試題的 T 不在庫）。測試題不遮。
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import id_common as C  # noqa: E402

MODES = ("solo", "full")
SIDES = ("tgt", "opp")
FIELDS = ("top_id", "top_p", "rdist", "ent", "pmax", "mass", "rankhead")
DT = dict(top_id=np.int16, top_p=np.float16, rdist=np.float32, ent=np.float32, pmax=np.float32, mass=np.float32, rankhead=np.float16,
          ptrue=np.float32, rktrue=np.int32)


def load_model(ckpt, nplayers, device, which="ema"):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    m = C.build_model(nplayers, cfg, device)
    m.load_state_dict(ck[which])
    m.eval()
    return m, cfg, ck


def calibrate(model, G, hold_rows, player, rank, rank_onehot, symt, log, views=("id", "tta7", "id+tta7")):
    """在留出集上選視角（solo 模式 NLL 最低者）並各模式擬合溫度。回傳 dict 並含報告文字。"""
    taus = list(np.round(np.linspace(0.5, 3.0, 26), 3))
    best, lines, table = None, [], {}
    for view in views:
        for mode in MODES:
            r = C.holdout_eval(model, G, hold_rows, player, rank, rank_onehot, symt, mode == "solo", view, taus=taus)
            j = int(np.argmin(r["nll"]))
            table[(view, mode)] = (taus[j], float(r["nll"][j]), float(r["nll"][taus.index(1.0)]), r)
            lines.append(C.fmt_eval(f"視角 {view}、{mode}", r, float(r["nll"][j])) + f"；最佳溫度 {taus[j]}（NLL 未校準 {r['nll'][taus.index(1.0)]:.3f}）")
            log("  " + lines[-1])
    view = min(views, key=lambda v: table[(v, "solo")][1])
    cal = dict(view=view, tau_solo=float(table[(view, "solo")][0]), tau_full=float(table[(view, "full")][0]),
               nll_solo=table[(view, "solo")][1], nll_full=table[(view, "full")][1], report=lines)
    # pmax 可靠度表（校準後，視角固定）
    rel = []
    for mode in MODES:
        r = C.holdout_eval(model, G, hold_rows, player, rank, rank_onehot, symt, mode == "solo", view, tau=cal["tau_" + mode])
        hit = (r["pred_top1"] == player[hold_rows])
        edges = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0001]
        rel.append(f"[可靠度 {mode}，視角 {view}，溫度 {cal['tau_' + mode]}] pmax 區間：盤數占比 / 實際 top-1 命中率 / 平均 pmax")
        for a, b in zip(edges[:-1], edges[1:]):
            m = (r["pmax"] >= a) & (r["pmax"] < b)
            if m.sum():
                rel.append(f"   [{a:.2f}, {min(b, 1.0):.2f})：{m.mean():.4f} / {hit[m].mean():.4f} / {r['pmax'][m].mean():.4f}（{int(m.sum()):,} 盤）")
        cal["final_" + mode] = {k: v for k, v in r.items() if not hasattr(v, "shape")}
    cal["reliability"] = rel
    for l in rel:
        log("  " + l)
    return cal


@torch.no_grad()
def infer_set(model, Gs, rows, tc, tmask, cal, rank_onehot, symt, out_dir, name, shard, log, with_true, bs=512):
    """rows：Gs 內的列號（numpy）；tc：每列目標方執色；tmask：每列要遮掉的玩家（-1 不遮）。每 shard 盤存一個檔，已存在的跳過。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    nsh = (n + shard - 1) // shard
    t0 = time.time()
    done_games = 0
    for si in range(nsh):
        path = out_dir / f"{name}_{si:05d}.npz"
        a, b = si * shard, min(n, (si + 1) * shard)
        if path.exists():
            done_games += b - a
            continue
        r, c, tm = rows[a:b], tc[a:b], tmask[a:b]
        tm_t = torch.as_tensor(tm, dtype=torch.long, device=Gs.device)
        res = {"rows": r.astype(np.int64)}
        for side in SIDES:
            sc = c if side == "tgt" else 1 - c
            for mode in MODES:
                parts = {}
                for s, lg, rk in C.iter_logits(model, Gs, r, sc, mode == "solo", cal["view"], symt, bs):
                    e = s + len(lg)
                    pp = C.postprocess(lg, rk, cal["tau_" + mode], rank_onehot, mask_idx=tm_t[s:e] if (tm >= 0).any() else None,
                                       true_idx=tm_t[s:e] if (with_true and side == "tgt") else None)
                    for k, v in pp.items():
                        parts.setdefault(k, []).append(v.cpu())
                for k, v in parts.items():
                    res[f"{side}_{mode}_{k}"] = torch.cat(v).numpy().astype(DT[k])
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **res)
        tmp.replace(path)
        done_games += b - a
        el = time.time() - t0
        log(f"[推論 {name}] 分片 {si + 1}/{nsh}（{b:,}/{n:,} 盤；每盤含 2 方 x 2 模式 x {len(C.view_list(cal['view']))} 視角）；{el:.0f} 秒")


def merge_shards(out_dir, name, out_path, extra=None):
    out_dir = Path(out_dir)
    files = sorted(out_dir.glob(f"{name}_?????.npz"))
    assert files, f"找不到 {name} 的分片"
    acc = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            acc.setdefault(k, []).append(z[k])
    res = {k: np.concatenate(v) for k, v in acc.items()}
    if extra:
        res.update(extra)
    tmp = Path(str(out_path) + ".tmp.npz")
    np.savez_compressed(tmp, **res)
    Path(tmp).replace(out_path)
    return res


def selfcheck_postprocess(device, log):
    """合成資料驗證遮罩：T 的 logit 非常大時，遮罩後前 64 名不含 T、完整後驗總和為 1；未遮罩的 ptrue 接近 1。"""
    torch.manual_seed(0)
    P = 500
    lg = torch.randn(32, P, device=device)
    ti = torch.randint(0, P, (32,), device=device)
    lg[torch.arange(32), ti] += 40.0
    onehot = torch.zeros(P, 10, device=device)
    onehot[torch.arange(P), torch.arange(P) % 10] = 1
    rk = torch.randn(32, 10, device=device)
    m = C.postprocess(lg, rk, 1.0, onehot, mask_idx=ti, true_idx=ti, topk=64)
    assert not (m["top_id"].long() == ti[:, None]).any(), "遮罩後前 64 名仍含 T"
    assert torch.allclose(m["rdist"].sum(1), torch.ones(32, device=device), atol=1e-4), "遮罩後等級分布總和不是 1"
    assert (m["ptrue"] > 0.99).all() and (m["rktrue"] == 1).all(), "未遮罩的 ptrue/rktrue 不對"
    assert (m["pmax"] < 0.99).all(), "遮罩後 pmax 仍接近 1"
    m0 = C.postprocess(lg, rk, 1.0, onehot, mask_idx=torch.full_like(ti, -1), true_idx=None, topk=64)
    assert (m0["top_id"][:, 0].long() == ti).all() and (m0["pmax"] > 0.99).all(), "mask_idx = -1 時不應遮罩"
    log("自我檢查（合成資料）：T 遮罩、完整後驗等級分布、未遮罩 ptrue 皆正確")


def check_result(path, tidx=None, log=print, is_val=True):
    """檢查推論輸出：形狀、有限值、遞減、機率總和；驗證題另外確認每一個 tgt/opp x solo/full 的前 64 名都不含 T。"""
    z = np.load(path)
    n = len(z["rows"])
    for side in SIDES:
        for mode in MODES:
            p = f"{side}_{mode}_"
            assert z[p + "top_id"].shape == (n, C.TOPK) and z[p + "top_p"].shape == (n, C.TOPK) and z[p + "rdist"].shape == (n, 10), p
            for f in ("top_p", "rdist", "ent", "pmax", "mass", "rankhead"):
                assert np.isfinite(z[p + f].astype(np.float32)).all(), (p, f)
            tp = z[p + "top_p"].astype(np.float32)
            assert (np.diff(tp, axis=1) <= 1e-3).all(), (p, "前 64 名機率不是遞減")
            assert (tp.sum(1) <= 1.002).all() and (np.abs(z[p + "rdist"].sum(1) - 1) < 1e-3).all(), (p, "機率總和")
            assert (z[p + "top_id"] >= 0).all()
            if is_val and tidx is not None:
                assert not (z[p + "top_id"].astype(np.int64) == tidx[:, None]).any(), f"{p}：前 64 名含被遮罩的 T"
    log(f"檢查通過：{Path(path).name}（{n:,} 盤；4 組 side x mode 的形狀、有限值、遞減、總和" + ("、T 遮罩" if is_val and tidx is not None else "") + "）")
    return z
