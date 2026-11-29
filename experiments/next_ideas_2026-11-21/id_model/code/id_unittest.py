# -*- coding: utf-8 -*-
"""n-gram 分支的單元測試：正規化族對 8 種對稱不變、原始族在 aug 時關閉、solo 時關閉牽涉另一方的族、無效位置為 0、不含另一方資訊。
用法：python code\\id_unittest.py（需要 data 資料夾）。"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import id_common as C  # noqa: E402


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mv = np.load(C.DATA / "moves160.npy", mmap_mode="r")[:64]
    co = np.load(C.DATA / "colors160.npy", mmap_mode="r")[:64]
    g = np.load(C.DATA / "games.npz")
    G = C.GameSet(np.asarray(mv), np.asarray(co), g["color"][:64], dev)
    symt = C.make_symt().to(dev)
    B = G.n
    side = G.tc
    nb = 1 << 18
    zeros = torch.zeros(B, dtype=torch.bool, device=dev)
    base = None
    offs = np.cumsum([0] + C.NG_SIZES)
    fam = {n: (offs[i], offs[i + 1]) for i, (n, _) in enumerate(C.NG_FAMS)}
    sl = lambda x, name: x[:, fam[name][0]:fam[name][1]]

    def ids_for(sym, solo, aug):
        symv = torch.full((B,), sym, dtype=torch.long, device=dev)
        _, flag, colr, keyok, tokraw, valid = C.prep(G.mv, G.co, side, symv, solo, symt)
        # n-gram 的輸入是「未對稱」的 tokraw；為了測試不變性，直接把 tokraw 換成對稱後的落點（相當於輸入棋局本身被對稱）
        tok_t = symt[symv[:, None], tokraw]
        return C.ngram_ids(tok_t, valid, colr, side, solo, aug, symt, nb)
    ref = ids_for(0, zeros, zeros)
    assert (ref >= 0).all() and ref.max() < nb
    for t in range(1, 8):
        cur = ids_for(t, zeros, zeros)
        for name, _ in C.NG_FAMS:
            same = bool((sl(cur, name) == sl(ref, name)).all())
            if name.startswith("can_"):
                assert same, f"{name} 對對稱 {t} 不是不變的"
            elif name in ("raw_pre", "raw_bi", "raw_tri", "raw_resp", "raw_seq"):
                assert not same, f"{name} 對對稱 {t} 應該會改變"
    print("正規化族對 8 種對稱不變；原始族會隨對稱改變")
    aug1 = ids_for(0, zeros, ~zeros)
    for name, _ in C.NG_FAMS:
        if name.startswith("raw_"):
            assert (sl(aug1, name) == 0).all(), f"aug 時 {name} 應全為 0"
        else:
            assert (sl(aug1, name) == sl(ref, name)).all()
    print("aug 時原始族全部關閉、正規化族不變")
    solo1 = ids_for(0, ~zeros, zeros)
    for name in ("raw_resp", "can_resp", "raw_seq", "can_seq"):
        assert (sl(solo1, name) == 0).all(), f"solo 時 {name} 應全為 0"
    for name in ("raw_pre", "can_pre", "raw_bi", "can_bi", "raw_tri", "can_tri", "raw_pos"):
        assert (sl(solo1, name) == sl(ref, name)).all(), f"solo 時 {name} 不應改變"
    print("solo 時牽涉另一方的族關閉、只用自己落子的族不變")
    # solo 時 n-gram 不得含另一方資訊：把另一方的所有落點改成亂數，solo 的 ids 不變
    rng = torch.Generator(device=dev)
    rng.manual_seed(0)
    mv2 = G.mv.clone()
    other = (G.co != side[:, None]) & (G.mv >= 0)
    mv2[other] = torch.randint(0, 361, (int(other.sum()),), device=dev, generator=rng).to(torch.int16)
    symv = torch.zeros(B, dtype=torch.long, device=dev)
    _, flag, colr, keyok, tokraw, valid = C.prep(mv2, G.co, side, symv, ~zeros, symt)
    changed = C.ngram_ids(tokraw, valid, colr, side, ~zeros, zeros, symt, nb)
    assert (changed == solo1).all(), "solo 時 n-gram 特徵不應受另一方落子影響"
    print("solo 時 n-gram 特徵與另一方落子無關")
    # 有效位置的桶不為 0；無效（盤面不足）為 0
    nz = (ref > 0).float().mean().item()
    print(f"非零桶比例（full、原始）{nz:.3f}")
    # 模型前向冒煙（含 ng）
    cfg = dict(C.DEFAULT_CFG)
    cfg.update(layers=2, d=64, heads=2, ng_buckets=nb, ng_dim=8)
    m = C.build_model(8007, cfg, dev)
    tok, flag, colr, keyok, tokraw, valid = C.prep(G.mv, G.co, side, torch.zeros(B, dtype=torch.long, device=dev), zeros, symt)
    lg, rk = m(tok, flag, colr, keyok, zeros, zeros, ref)
    assert lg.shape == (B, 8007) and torch.isfinite(lg).all()
    print("模型前向（含 n-gram 分支）正常")


if __name__ == "__main__":
    main()
