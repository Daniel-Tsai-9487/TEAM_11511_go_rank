"""SGF 棋步解析與快速盤面重播。

棋步編碼：idx = row * 19 + col，row 取 SGF 座標第二個字母、col 取第一個字母；
虛手（B[] 或 B[tt]）編為 PASS=361。顏色另存：0 = 黑、1 = 白。
提子規則與 sgfmill.boards.Board.play 相同：先提對方無氣棋塊，再移除己方無氣棋塊（允許自殺）。
"""
import re

import numpy as np

from .config import BOARD, PASS

_MOVE_RE = re.compile(r";([BW])\[([a-z]{0,2})\]")
N = BOARD * BOARD

NEIGHBORS = []
for _p in range(N):
    _r, _c = divmod(_p, BOARD)
    _nb = []
    if _r > 0:
        _nb.append(_p - BOARD)
    if _r < BOARD - 1:
        _nb.append(_p + BOARD)
    if _c > 0:
        _nb.append(_p - 1)
    if _c < BOARD - 1:
        _nb.append(_p + 1)
    NEIGHBORS.append(tuple(_nb))


def parse_sgf(sgf: str):
    """回傳 (moves int16, colors int8)。無法解析的座標視為虛手並計入 bad。"""
    found = _MOVE_RE.findall(sgf)
    moves = np.empty(len(found), dtype=np.int16)
    colors = np.empty(len(found), dtype=np.int8)
    bad = 0
    for i, (c, p) in enumerate(found):
        colors[i] = 0 if c == "B" else 1
        if len(p) == 2 and p != "tt" and p[0] <= "s" and p[1] <= "s":
            moves[i] = (ord(p[1]) - 97) * BOARD + (ord(p[0]) - 97)
        else:
            if p not in ("", "tt"):
                bad += 1
            moves[i] = PASS
    return moves, colors, bad


def _group_and_libs(board, start):
    color = board[start]
    stack = [start]
    group = {start}
    has_lib = False
    while stack:
        p = stack.pop()
        for q in NEIGHBORS[p]:
            v = board[q]
            if v == 0:
                has_lib = True
            elif v == color and q not in group:
                group.add(q)
                stack.append(q)
    return group, has_lib


def replay(moves, colors, black_stones=()):
    """重播整盤棋。回傳 states (T+1, 361) int8：第 0 列為開局盤面（預設空盤），第 t 列為第 t 手之後的盤面。
    黑 = 1、白 = -1。落在已有棋子的點（資料錯誤）時忽略該手，盤面不變，並計入 illegal。
    black_stones：開局前就在盤上的黑子（讓子石），見 restore_handicap。"""
    board = [0] * N
    T = len(moves)
    states = np.zeros((T + 1, N), dtype=np.int8)
    cur = np.zeros(N, dtype=np.int8)
    for s in black_stones:
        board[s] = 1
        cur[s] = 1
    states[0] = cur
    illegal = 0
    for t in range(T):
        m = int(moves[t])
        if m != PASS:
            if board[m] != 0:
                illegal += 1
            else:
                me = 1 if colors[t] == 0 else -1
                board[m] = me
                cur[m] = me
                for q in NEIGHBORS[m]:
                    if board[q] == -me:
                        grp, lib = _group_and_libs(board, q)
                        if not lib:
                            for s in grp:
                                board[s] = 0
                                cur[s] = 0
                grp, lib = _group_and_libs(board, m)
                if not lib:
                    for s in grp:
                        board[s] = 0
                        cur[s] = 0
        states[t + 1] = cur
    return states, illegal


# 官方 Q&A（10/22）的標準讓子點（SGF 座標）。訓練資料 v1.1 只補了 HD[n]，讓子石沒有記錄
HANDICAP_POINTS = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj",
                   7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}
_HD_RE = re.compile(r"HD\[(\d+)\]")


def sgf_handicap(sgf: str) -> int:
    """SGF 的 HD[n]（讓子數），沒有時視為 0（互先）。"""
    m = _HD_RE.search(sgf)
    return int(m.group(1)) if m else 0


def restore_handicap(colors, target_color, hd, color_is_actual=True):
    """依官方 Q&A 還原讓子棋（HD 2 到 9）：SGF 的黑白標記與實際相反、讓子石沒有記錄。
    回傳（實際顏色, 目標玩家的顏色, 黑方讓子石位置）；HD 0、1 原樣回傳。
    color_is_actual：CSV 的 color 欄位是否已是實際顏色（是的話目標玩家顏色不變，否則一起對調）。
    讓子石屬於 SGF 標 W 的一方，見 experiments/hd_v11_2026-11-02/stone_owner.txt。"""
    if hd < 2:
        return colors, target_color, ()
    stones = tuple((ord(p[1]) - 97) * BOARD + (ord(p[0]) - 97) for p in HANDICAP_POINTS[min(hd, 9)].split())
    return 1 - np.asarray(colors), target_color if color_is_actual else 1 - target_color, stones


def official_rank_features(states, history_length: int = 250):
    """與官方 SGFParseRankPrediction 相同的特徵：(2 * history_length, 19, 19) uint8。
    取最後 history_length 個盤面（含初始空盤），不足時前面補空盤；
    每個盤面依序為黑子平面、白子平面。方向依官方 sgfmill 取法換算（順時針轉 90 度）。"""
    T1 = states.shape[0]
    h = np.zeros((history_length, N), dtype=np.int8)
    take = min(history_length, T1)
    h[history_length - take:] = states[T1 - take:]
    h = h.reshape(history_length, BOARD, BOARD)
    h = np.rot90(h, k=-1, axes=(1, 2))
    feat = np.empty((history_length, 2, BOARD, BOARD), dtype=np.uint8)
    feat[:, 0] = h == 1
    feat[:, 1] = h == -1
    return feat.reshape(2 * history_length, BOARD, BOARD)


def liberty_counts(board):
    """每個點所屬棋串的氣數（空點為 0）。board：長度 361 的 list（1 黑、-1 白、0 空）。"""
    libs = [0] * N
    seen = [False] * N
    for p in range(N):
        if board[p] == 0 or seen[p]:
            continue
        color = board[p]
        stack = [p]
        group = [p]
        seen[p] = True
        lib = set()
        while stack:
            q = stack.pop()
            for r in NEIGHBORS[q]:
                v = board[r]
                if v == 0:
                    lib.add(r)
                elif v == color and not seen[r]:
                    seen[r] = True
                    stack.append(r)
                    group.append(r)
        n = len(lib)
        for q in group:
            libs[q] = n
    return libs


MOVE_PLANES = 30
PLAYED_PLANE = 26  # 本手落點平面的通道索引
PHASE_PLANE = 29   # 對局進度平面（uint8 存 0 到 255，模型端除以 255）


def move_layout(hist=8, last=4, hd=False):
    """逐手特徵的平面配置（hist 個局面、最近 last 手），回傳（平面數, 本手平面, 對局進度平面）。
    預設 8 個局面、4 手即正式的 30 張：(30, 26, 29)。執色平面固定在本手平面 + 1、全 1 平面在 + 2。
    hd：在最後多加 2 張讓子常數平面（本手平面 + 4 為讓先、+ 5 為讓子數 2 到 9），用於讓子實驗。"""
    played = 2 * hist + 6 + last
    return played + 4 + (2 if hd else 0), played, played + 3


def move_features(states, moves, t, me, hist=8, last=4, hd=None,
                  skip_lib=False, skip_ones=False):
    """第 t 手（目標玩家下的手）的逐手特徵，uint8，以目標玩家（me：1 黑、-1 白）為視角。預設（hist 8、last 4）為 30 張：
    0-7 己方棋子、8-15 對方棋子（第 t 手之前的局面，以及再往前 7 個局面）、
    16-18 己方 1/2/3+ 氣、19-21 對方 1/2/3+ 氣、22-25 最近 4 手位置、26 本手位置、
    27 執色（黑 = 1）、28 全 1、29 對局進度 min(t, 510) // 2。
    hist、last 改變時依同樣順序排列（見 move_layout），用於歷史長度的消融。
    hd 不是 None 時多 2 張讓子常數平面：讓先（HD 1）為 1；讓子棋（HD 2 到 9）存讓子數。"""
    n_planes, played, phase = move_layout(hist, last, hd is not None)
    x = np.zeros((n_planes, N), dtype=np.uint8)
    for k in range(hist):
        s = t - k
        if s < 0:
            break
        st = states[s]
        x[k] = st == me
        x[hist + k] = st == -me
    b = 2 * hist
    if not skip_lib:
        cur = states[t]
        libs = np.asarray(liberty_counts(cur.tolist()))
        own, opp = cur == me, cur == -me
        x[b], x[b + 1], x[b + 2] = own & (libs == 1), own & (libs == 2), own & (libs >= 3)
        x[b + 3], x[b + 4], x[b + 5] = opp & (libs == 1), opp & (libs == 2), opp & (libs >= 3)
    for j in range(last):
        s = t - 1 - j
        if s >= 0 and moves[s] != PASS:
            x[b + 6 + j, moves[s]] = 1
    if moves[t] != PASS:
        x[played, moves[t]] = 1
    x[played + 1] = 1 if me == 1 else 0
    if not skip_ones:
        x[played + 2] = 1
    x[phase] = min(t, 510) // 2
    if hd is not None:
        x[played + 4] = 1 if hd == 1 else 0
        x[played + 5] = hd if hd >= 2 else 0
    return x.reshape(n_planes, BOARD, BOARD)


def perspective_rank_features(states, target_color, history_length: int = 250):
    """官方特徵改成目標玩家視角：每個盤面依序為「目標玩家的子」「對手的子」，
    最後加一個常數平面標示目標玩家執色（黑 = 1、白 = 0），共 2 * history_length + 1 通道。
    target_color：0 = 黑、1 = 白（與 meta.color 相同）。"""
    feat = official_rank_features(states, history_length).reshape(history_length, 2, BOARD, BOARD)
    if target_color == 1:
        feat = feat[:, ::-1]
    color_plane = np.full((1, BOARD, BOARD), 1 if target_color == 0 else 0, dtype=np.uint8)
    return np.concatenate([feat.reshape(2 * history_length, BOARD, BOARD), color_plane])
