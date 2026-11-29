# -*- coding: utf-8 -*-
"""matcher_m3 第一步：多分塊留出盤。
HD<=1 的訓練盤以與 match2 相同的亂數 (seed 20261121) 取 u：
  評估留出盤 E：u < 0.03（與 match2 的 split 1 完全相同）；
  訓練分塊 b = 0..NB-1：0.03 + 0.03 b <= u < 0.06 + 0.03 b（b = 0 與 match2 的 split 0 完全相同）。
輸出 <GO_DATA_ROOT>\\m3_work\\hold3.pkl、G3_<族>.npz（12 族，列序同 H3）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3lib import *  # noqa

OLD = PROJECT / "experiments" / "train_overlap_2026-11-17"
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(NXT / "match2"))
from tools_no_throttle import no_throttle

no_throttle()
import build_profiles as bp
import build_newfam as bn
from src.config import CACHE_DIR


def main():
    meta = pd.read_pickle(CACHE_DIR / "meta.pkl")[["player_id", "rank_id", "color", "n_moves"]]
    hd = np.load(CACHE_DIR / "hd_v11.npy").astype(np.int64)
    M, C, lens, last = bp.extract_train()
    tc = meta.color.values.astype(np.int8)
    prof = pd.read_pickle(OLD_DATA / "tables.pkl")["prof"]
    key = meta.player_id.values + "|" + meta.color.astype(str).values
    keys, prow = np.unique(key, return_inverse=True)
    assert (keys == prof.key.values).all()
    ok = hd <= 1
    u = np.random.default_rng(20261121).random(len(meta))
    blk = np.full(len(meta), -1, np.int8)
    blk[ok & (u < 0.03)] = E_BLK
    for b in range(NB):
        blk[ok & (u >= 0.03 + 0.03 * b) & (u < 0.06 + 0.03 * b)] = b
    gid = np.flatnonzero(blk >= 0)
    H = pd.DataFrame(dict(gid=gid, prow=prow[gid], color=tc[gid], blk=blk[gid], rank_id=meta.rank_id.values[gid],
                          player_id=meta.player_id.values[gid], n_moves=lens[gid], last_own=(last[gid] == tc[gid]).astype(np.int8), hd=hd[gid]))
    old = pd.read_pickle(M2D / "hold.pkl")["H"]
    assert (old.gid.values[old.split.values == 1] == H.gid.values[H.blk.values == E_BLK]).all(), "E 與 match2 split 1 不一致"
    assert (old.gid.values[old.split.values == 0] == H.gid.values[H.blk.values == 0]).all(), "分塊 0 與 match2 split 0 不一致"
    log(f"H3：E {int((H.blk == E_BLK).sum()):,}；分塊 " + "、".join(f"{b}:{int((H.blk == b).sum()):,}" for b in range(NB)))
    pd.to_pickle(dict(H=H), WORK / "hold3.pkl")
    Mg, Cg, tg = M[gid], C[gid], tc[gid]
    for fam in FAMS12:
        if fam in NEWF:
            u_ = np.load(M2D / "fam" / f"vocab_{fam}.npy")
            r_, c_ = bn.chunked(Mg, Cg, tg, fam)
            G, _ = bn.to_csr(r_, c_, len(gid), u_)
        else:
            u_ = np.load(OPP_DATA / f"vocab_{fam}.npy")
            r_, c_ = bp.tokens(Mg, Cg, tg, fam)
            j = np.searchsorted(u_, c_)
            jc = np.minimum(j, len(u_) - 1)
            assert (u_[jc] == c_).all(), fam
            G = sparse.csr_matrix((np.ones(len(c_), np.float32), (r_.astype(np.int32), jc.astype(np.int32))), shape=(len(gid), len(u_)))
            G.sum_duplicates()
        sparse.save_npz(WORK / f"G3_{fam}.npz", G)
        log(f"{fam}：{G.nnz:,}")
    # 一致性：E 的列與 match2 G_H 逐列相同
    for fam in ("raw_own", "corner"):
        Go = sparse.load_npz((M2D / "fam" if fam in NEWF else M2D) / f"G_H_{fam}.npz").tocsr()
        Gn = sparse.load_npz(WORK / f"G3_{fam}.npz").tocsr()
        a = Go[np.flatnonzero(old.split.values == 1)]
        b = Gn[np.flatnonzero(H.blk.values == E_BLK)]
        print(fam, "E 列與 match2 G_H 最大差", abs(a - b).max())
    log("完成")


if __name__ == "__main__":
    main()
