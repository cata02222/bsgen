import bisect
import contextlib
import copy
import json
import threading
from pathlib import Path

import numpy as np
import torch

from . import checks
from . import pattern as pattern_levels
from . import tokens
from .data import (AHEAD, HIT_SLOTS, MEM_BEATS, REPEAT_SIM, SLOT_TICKS, beat_mel, beat_prints, beat_to_sec, best_match, hit_roll, memory_input, memory_match,
                   overview_rel, song_overview, tempo_roll)
from .model import Generator, GraphStep, SharedStep
from .stats import off_flow
from .tokens import (ARC, BOMB, CHAIN, CONTEXT, NOTE, OBJ_ARCS, OBJ_BOMBS, OBJ_CHAINS, OBJ_WALLS, SWING, TICKS, VOCAB, WALL,
                     WINDOW)

FOREHAND_DIRS = {0: {1, 6, 7, 3, 8}, 1: {1, 6, 7, 2, 8}}
BACKHAND_DIRS = {0: {0, 4, 5, 2, 8}, 1: {0, 4, 5, 3, 8}}
OPENING_DIRS = {1, 6, 7, 8}
DIR_ANGLE = {0: 180, 1: 0, 2: 270, 3: 90, 4: 225, 5: 135, 6: 315, 7: 45}
SLIDE_TURN = 45
SLIDE_GAP_S = 0.05
FLOOR_STARS, FLOOR_RATES = (6.5,), (16, 32)
FLOOR_EVERY = 16 * TICKS
FLOOR_MIN_S, FLOOR_FAR_S = 0.3, 0.8
FLOOR_CELLS = {0, 1, 2, 3}
FLOOR_PER_MIN, FLOOR_GRACE = 0.5, 1
FAST_S, FAST_SPAN_S = 0.25, 30.0
FAST_STARS, FAST_CAPS = (6.5, 8.5, 11.0), (2, 3, 5, 12)
AIR_CUE_STARS, AIR_CUE_S = (5.0, 9.0), (0.35, 1.0)
HAND_FAST_S, HAND_FAST_SPAN_S = 0.14, 15.0
HAND_FAST_STARS, HAND_FAST_CAPS = (4, 5, 6, 7, 8, 9, 10, 11, 13), (1, 1, 9, 16, 65, 110, 155, 209, 252)
HAND_BUDGET_STARS, HAND_PER_MIN, HAND_GRACE = (4.0, 5.0, 5.5, 6.0, 6.5, 7.0), (0.25, 0.5, 1.0, 3.0, 6.0, np.inf), 1


def floor_args(beat_times, stars):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    rate = FLOOR_RATES[int(np.searchsorted(FLOOR_STARS, stars, side="right"))] if stars is not None else 0
    return rate, int(np.ceil(FLOOR_MIN_S / spb * TICKS)), max(1, int(FLOOR_FAR_S / spb * TICKS))


def fast_args(beat_times, stars):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    cap = FAST_CAPS[int(np.searchsorted(FAST_STARS, stars, side="right"))] if stars is not None else 0
    cue = int(np.ceil(float(np.interp(stars, AIR_CUE_STARS, AIR_CUE_S)) / spb * TICKS)) if stars is not None else 0
    return cap, int(np.ceil(FAST_S / spb * TICKS)), int(FAST_SPAN_S / spb * TICKS), cue


def hand_args(beat_times, stars):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    cap = max(int(np.interp(stars, HAND_FAST_STARS, HAND_FAST_CAPS)), 1) if stars is not None else 0
    return cap, int(np.ceil(HAND_FAST_S / spb * TICKS)), int(HAND_FAST_SPAN_S / spb * TICKS)


def hand_budget(stars):
    if stars is None or stars >= HAND_BUDGET_STARS[-1]:
        return np.inf
    return float(np.interp(stars, HAND_BUDGET_STARS[:-1], HAND_PER_MIN[:-1]))


def fast_hand_count(ev, gap):
    n = 0
    for h in (0, 1):
        notes = np.unique(ev["tick"][(ev["kind"] == NOTE) & (ev["hand"] == h)])
        sw = ev["tick"][(ev["kind"] == SWING) & (ev["hand"] == h) & ~ev["air"]]
        j = np.searchsorted(notes, sw) - 1
        ok = j >= 0
        n += int(np.sum(sw[ok] - notes[j[ok]] < gap))
    return n


def slide_gap_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return max(1, int(SLIDE_GAP_S / spb * TICKS))


SWING_GAP = TICKS // 4
SWING_GAP_STARS, SWING_GAP_MS = [8, 12], [85, 60]


def swing_gap_ticks(beat_times, stars):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    ms = float(np.interp(stars if stars is not None else SWING_GAP_STARS[-1], SWING_GAP_STARS, SWING_GAP_MS))
    return max(SWING_GAP, int(np.ceil(ms / 1000 / spb * TICKS)))
DOWN_DIRS, UP_DIRS = {1, 6, 7}, {0, 4, 5}
UNCROSS_STARS = 5.0
HAND_COLS = {0: (0, 1), 1: (2, 3)}


def _move_angle(a, b):
    return float(np.degrees(np.arctan2(b % 4 - a % 4, a // 4 - b // 4))) % 360


def _turn(a, b):
    return abs((a - b + 180) % 360 - 180)


def _comes_through(c, o, d):
    return (d != 8 and max(abs(c % 4 - o % 4), abs(c // 4 - o // 4)) == 1
            and _turn(_move_angle(c, o), DIR_ANGLE[d] + 180) < 1)


CLASH = [[[_comes_through(c, o, d) for d in range(9)] for o in range(12)] for c in range(12)]

def _split_touch(c, d, o, od):
    if c % 4 != o % 4 or c % 4 not in (0, 3) or abs(c // 4 - o // 4) != 1:
        return False
    (low, ld), (high, hd) = sorted(((c, d), (o, od)))
    down, up = (6, 4) if c % 4 == 0 else (7, 5)
    return ld == down and hd == up


PAIR_BAD = [CLASH[c][o][d] or CLASH[o][c][od] or checks.clap(c % 4, c // 4, d, o % 4, o // 4, od)
            or checks.in_path(c % 4, c // 4, d, o % 4, o // 4, od) or _split_touch(c, d, o, od)
            for c in range(12) for d in range(9) for o in range(12) for od in range(9)]


def _chain_tail(c, d):
    if d not in tokens.DIR_STEP:
        return -1
    x, y = c % 4 + tokens.DIR_STEP[d][0], c // 4 + tokens.DIR_STEP[d][1]
    return y * 4 + x if 0 <= x <= 3 and 0 <= y <= 2 else -1


CHAIN_TAIL = [[_chain_tail(c, d) for d in range(9)] for c in range(12)]
MAX_STACK = 4
MAX_GAP = 96
BOMB_GAP, BOMB_GAP_RATE = 48, 0.5
MAX_INTRO = 48
BEHIND_WALL_M = 11.0


def behind_wall_ticks(njs, beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return max(int(round(BEHIND_WALL_M / max(njs, 1.0) / spb * TICKS)), 1)


DOUBLE_GAP_S = 0.08


def double_gap_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return int(np.ceil(DOUBLE_GAP_S / spb * TICKS))


CELL_GAP_BEATS, CELL_GAP_S = 0.25, 0.06


def cell_gap_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return max(int(round(CELL_GAP_BEATS * TICKS)), int(np.ceil(CELL_GAP_S / spb * TICKS)))


NEAR_GAP_S = 0.04


def near_gap_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return int(np.ceil(NEAR_GAP_S / spb * TICKS))


VISION_GAP_S = 0.3
VISION_STARS, VISION_S = [3.5, 6.5, 9.5, 12.5], [0.5, 0.45, 0.4, 0.35]

STAIR_S = 0.15
STEP_XY = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}
STAIR_CELL = [[-1] * 9 for _ in range(12)]
for _c in range(12):
    for _d, (_dx, _dy) in STEP_XY.items():
        _x, _y = _c % 4 + _dx, _c // 4 + _dy
        STAIR_CELL[_c][_d] = _y * 4 + _x if 0 <= _x < 4 and 0 <= _y < 3 else -1


CROSS_GAP_S = 0.2
CROSS_STARS = (2.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13.5)
CROSS_RATES = (0.017, 0.042, 0.101, 0.144, 0.193, 0.204, 0.253)
CROSS_PRIOR, CROSS_PUSH, CROSS_MAX = 40, 1.5, 4.0
CROSS_CELLS = {h: [c for c in range(12) if c % 4 not in HAND_COLS[h]] for h in (0, 1)}
PAIR_STARS = (2.5, 3.5, 5.5, 7.5, 9.5, 12.5, 13.5)
PAIR_OFF = (0.28, 0.37, 0.47, 0.55, 0.57, 0.57, 0.65)
PAIR_CROSSED = (0.005, 0.022, 0.039, 0.077, 0.105, 0.157, 0.239)
PAIR_PRIOR = 20


def pair_crossed(left, right):
    return max(left) > min(right) or (3 in left and 3 in right) or (0 in left and 0 in right)


def cross_args(beat_times, stars):
    if stars is None or not CROSS_PUSH:
        return 0, 0, 0, 0
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    at = lambda v: int(round(float(np.interp(stars, CROSS_STARS if v is CROSS_RATES else PAIR_STARS, v)) * 10000))
    return int(round(CROSS_GAP_S / spb * TICKS)), at(CROSS_RATES), at(PAIR_OFF), at(PAIR_CROSSED)


def vision_gap_ticks(beat_times, stars=None):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    sec = VISION_GAP_S if stars is None else float(np.interp(stars, VISION_STARS, VISION_S))
    return int(np.ceil(sec / spb * TICKS))


def stair_gap_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return int(np.ceil(STAIR_S / spb * TICKS))


WALL_SWITCH_S = 0.60


def wall_switch_ticks(beat_times):
    spb = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5
    return int(np.ceil(WALL_SWITCH_S / spb * TICKS))


def off_flow_rate(ev):
    e = ev[ev["kind"] == NOTE]
    n = np.zeros(len(e), [("beat", "f8"), ("color", "i1"), ("cut_dir", "i1")])
    n["beat"], n["color"], n["cut_dir"] = e["tick"] / TICKS, e["hand"], e["dir"]
    return off_flow(n)


def hits(ev):
    return len(np.unique(ev["tick"][ev["kind"] == NOTE]))


def cell_bombs(ev):
    return np.bincount(ev["cell"][ev["kind"] == BOMB].astype(int), minlength=12)


def _wall_cells(shape):
    x, y, w, h = tokens.shape_of(shape)
    lanes = range(max(x, 0), min(x + w, 4))
    v2 = range(3) if y == 0 and h >= 3 else range(2, 3)
    layers = set(range(max(y, 0), min(y + h, 3))) | set(v2)
    cells = frozenset(ly * 4 + lx for lx in lanes for ly in layers)
    note_lanes = set(lanes)
    if y <= 1 and y + h >= 2:
        if x <= 1 < x + w:
            note_lanes.update((0, 1))
        if x <= 2 < x + w:
            note_lanes.update((2, 3))
    return cells, frozenset(ly * 4 + lx for lx in note_lanes for ly in range(3))


WALL_CELLS = [_wall_cells(sh) for sh in range(tokens.N_SHAPES)]


def _wall_head(shape):
    x, y, w, h = tokens.shape_of(shape)
    if not (y <= 1 and y + h >= 2):
        return 0
    return sum(1 << (lane - 1) for lane in (1, 2) if x <= lane < x + w)


WALL_HEAD = [_wall_head(sh) for sh in range(tokens.N_SHAPES)]
WALL_CAP, FEW_NOTES = 105, 4
DIP, BUSY, STEADY_AFTER, DIP_TRIES = 0.6, 0.95, 3, 3
PLAN_CFG = 0.0
BOMB_CAP_STARS, BOMB_CAP = [2, 6, 10, 14], [64, 178, 300, 474]
BOMB_RATIO = 1.0
BOMB_CELL_CAP = [37, 64, 95, 115]
BOMBS_AT_ONCE = 4
MAX_LOOP = 16
LOOP_PERIODS = 32
LOOP_MATCH = 0.85
LOOP_PENALTY = 4.0
VARIETY_BEATS, VARIETY_NOTES, VARIETY_FLOOR, VARIETY_PENALTY = 16, 32, 12, 0.75
DRY_BASE, DRY_ALLOWED, DRY_WINDOW, DRY_GROW = 1.75, 6, 512, 8
XTC_THRESHOLD = 0.1
XTC_FLOOR_STARS = (6.5, 8.0)
XTC_FLOOR = (0.0, 0.03)


def xtc_floor(stars):
    return float(np.interp(stars, XTC_FLOOR_STARS, XTC_FLOOR))


TOP_BIAS_STARS = (4.0, 6.0, 7.5, 9.0, 11.0)
TOP_BIAS = (0.1, 0.2, 0.26, 0.25, 0.0)
TOP_NOTES = [VOCAB.note(h, c, d) for h in (0, 1) for c in range(8, 12) for d in range(9)]


def top_bias(stars):
    return float(np.interp(stars, TOP_BIAS_STARS, TOP_BIAS))


NO_NOTE = 108
TURN_PENALTY, TURN_RATE = 2.5, 0.05
HOLD, HOLD_FROM, HOLD_GROW, HOLD_MAX = 0.0, 16, 16, 3
AIR_RATE, AIR_FROM, AIR_PUSH, AIR_MAX = 0.02, 40, 1.0, 3.0
AIR_ANY_STARS, AIR_ANY_RATE, AIR_ANY_PUSH, AIR_ANY_MAX = 6.5, 0.003, 10.0, 8.0
DOUBLE_SHARE, DOUBLE_FROM, DOUBLE_PUSH, DOUBLE_MAX = 0.35, 64, 2.0, 4.0
DOUBLE_FLOOR_STARS, DOUBLE_FLOOR = [2, 5.5, 8, 10, 12.5], [0.005, 0.024, 0.049, 0.076, 0.073]
DOUBLE_FLOOR_PUSH, DOUBLE_FLOOR_MAX = 2.0, 3.0
RATING_STARS = [1, 3, 5, 7, 9, 11, 13, 15]
TYPICAL_RATINGS = {"pass": [0.31, 1.36, 2.76, 4.37, 6.30, 8.41, 10.15, 10.55],
                   "acc": [3.28, 5.24, 6.82, 8.41, 9.94, 11.17, 12.04, 12.97],
                   "tech": [0.39, 1.59, 2.85, 3.96, 5.04, 5.70, 7.17, 9.79]}
STYLE_RATINGS = {
    "acc": ([1, 3, 5, 7], [0.31, 1.35, 2.32, 2.48], [3.28, 5.23, 6.32, 5.83], [0.39, 1.59, 2.46, 2.33]),
    "tech": ([5, 7, 9, 11, 13, 15], [3.49, 4.32, 5.20, 7.05, 9.29, 10.01], [7.09, 8.84, 10.10, 11.27, 12.12, 13.08],
             [6.33, 7.00, 7.33, 8.19, 9.12, 10.40]),
    "midspeed": ([5, 7, 9, 11, 13], [3.40, 4.51, 6.60, 8.01, 9.14], [7.43, 8.43, 9.89, 11.27, 12.60],
                 [3.32, 3.90, 4.61, 5.19, 6.58]),
    "speed": ([9, 11, 13], [9.74, 10.58, 11.55], [9.61, 10.99, 11.89], [2.79, 3.69, 4.77]),
}
TYPICAL_NPS = [1.18, 2.55, 3.91, 5.24, 6.80, 8.44, 9.64, 10.26]
STYLE_NPS = {"acc": [1.18, 2.55, 3.56, 3.45], "tech": [3.73, 4.96, 5.87, 7.21, 8.83, 9.74],
             "midspeed": [4.54, 5.39, 7.16, 8.75, 11.44], "speed": [7.97, 9.74, 11.12]}


def style_above(stars, style):
    return style in STYLE_RATINGS and stars is not None and stars > STYLE_RATINGS[style][0][-1] + 1


def typical_ratings_for(stars, style=None, every=False):
    if style in STYLE_RATINGS and STYLE_RATINGS[style][0][0] - 1 <= stars:
        xs, *vals = STYLE_RATINGS[style]
        out = {k: float(np.interp(stars, xs, v)) for k, v in zip(("pass", "acc", "tech"), vals)}
        return out | {"nps": float(np.interp(stars, xs, STYLE_NPS[style]))}
    out = {k: float(np.interp(stars, RATING_STARS, v)) for k, v in TYPICAL_RATINGS.items()
           if every or style is not None or k == "pass"}
    return out | {"nps": float(np.interp(stars, RATING_STARS, TYPICAL_NPS))}
ARC_PUSH = 3.0
WALL_STARS, WALL_RATE = [3, 7, 11, 13], [40, 50, 55, 70]
WALL_GAIN, WALL_PUSH, WALL_PULL = 2.0, 3.0, 3.0


WALL_GROUP = True


def group_top_p(pr, top_p, g0, g1):
    w = pr[:, g0:g1].sum(1, keepdim=True)
    rest = pr.clone()
    rest[:, g0:g1] = 0
    sp, si = torch.sort(rest, stable=True, dim=-1, descending=True)
    ahead = (w > 0) & (w >= sp)
    before = torch.cumsum(sp, -1) - sp + torch.where(ahead, w, torch.zeros_like(w))
    sp[before >= top_p] = 0
    keep = (rest * (rest > w)).sum(1, keepdim=True) < top_p
    gp, gi = torch.sort(pr[:, g0:g1], stable=True, dim=-1, descending=True)
    inside = (torch.cumsum(gp, -1) - gp) / w.clamp_min(1e-30)
    gp[~keep.expand_as(gp) | (inside >= top_p)] = 0
    out = torch.zeros_like(pr).scatter_(1, si, sp)
    out[:, g0:g1] = torch.zeros_like(gp).scatter_(1, gi, gp)
    return out


def wall_rate(stars):
    return float(np.interp(WALL_STARS[1] if stars is None else stars, WALL_STARS, WALL_RATE))


def wall_push(have, minutes, rate):
    if rate <= 0:
        return 0.0
    return float(np.clip(WALL_GAIN * np.log((rate * minutes + 1) / (have + 1)), -WALL_PULL, WALL_PUSH))
ARC_CAP, ARC_SPAN = 0.2, 16
ARC_PAIR_PEN, ARC_CHAIN_PEN = 2.5, 1.0
ARC_TURN_ADJ = {0: 0.0, 45: 0.0, 90: 1.5, 135: -0.09, 180: -0.27}
ARC_ROWS_ADJ = (0.14, 0.23, -0.46)
ARC_SHAPE = [round((0.0 if 8 in (a, b) else ARC_TURN_ADJ[int(abs((DIR_ANGLE[b] - DIR_ANGLE[a] + 180) % 360 - 180))]) + ARC_ROWS_ADJ[r], 3)
             for a in range(9) for b in range(9) for r in range(3)]
ARC_MIN_P = 0.04
ARC_LOG = None
AMOUNT_GAIN, AMOUNT_PUSH, AMOUNT_PULL = 2.0, 3.0, 3.0
AMOUNT_MIN_P = {"arcs": ARC_MIN_P, "chains": 0.02}


def amount_target(edges, stars, amount):
    from .data import AMOUNT_BAND
    lo, hi = edges[int(np.clip((stars or 0) // AMOUNT_BAND, 0, len(edges) - 1))]
    low, high = ((lo / 4, lo), (lo, hi), (hi, 4 * hi))[int(amount) - 1]
    return float(np.sqrt(max(low, 1e-6) * high))


def amount_push(have, notes, rate):
    return float(np.clip(AMOUNT_GAIN * np.log((rate * notes + 1) / (have + 1)), -AMOUNT_PULL, AMOUNT_PUSH))


def chain_hook(push, temp):
    def hook(lg, rules):
        sl = slice(VOCAB.chain0, VOCAB.chain0 + 2)
        if push > 0:
            near = torch.softmax(lg.float() / temp, -1)[:, sl].sum(1) >= AMOUNT_MIN_P["chains"]
            lg[near, sl] += push
        else:
            lg[:, sl] += push
    return hook


class LoopGuard:

    def __init__(self, max_loop=MAX_LOOP, dry=0.0, copy=None):
        self.limit = max_loop * TICKS
        self.dry, self.copy = dry, copy
        self.sym, self.ticks, self.codes = [], [], []
        self.expect = []
        self.overused = []
        self.repeats, self.stale = [], False

    def add(self, tick, hand, cell, d, check=True):
        gap = tick - self.ticks[-1] if self.ticks else 0
        self.sym.append((hand, cell, d, gap))
        self.ticks.append(tick)
        self.codes.append(((hand * 12 + cell) * 9 + d) * 10 ** 6 + gap)
        if len(self.sym) > max(4 * LOOP_PERIODS, DRY_WINDOW) + 64:
            del self.sym[:64], self.ticks[:64], self.codes[:64]
        self.stale = self.dry > 0
        self.expect, self.overused = [], []
        if check:
            self.check()

    def check(self):
        self.expect, self.overused = [], []
        if self.limit <= 0 or not self.ticks:
            return
        tick = self.ticks[-1]
        ticks = np.asarray(self.ticks)
        codes = np.asarray(self.codes)
        n = len(ticks)
        since = int(np.searchsorted(ticks, tick - VARIETY_BEATS * TICKS, "right"))
        recent = {s[:3] for s in self.sym[since:]}
        if n - since >= VARIETY_NOTES and len(recent) < VARIETY_FLOOR:
            amount = VARIETY_PENALTY * (VARIETY_FLOOR - len(recent))
            self.overused = [(*s, amount) for s in recent]
        first = int(np.searchsorted(ticks, tick - self.limit))
        if n - first < 4:
            return
        for p in range(1, LOOP_PERIODS + 1):
            if n - first < 2 * p or first < p:
                continue
            same = np.mean(codes[first:n] == codes[first - p:n - p])
            if same < LOOP_MATCH:
                continue
            start = first
            while start - p > 0 and self.sym[start - 1] == self.sym[start - 1 - p]:
                start -= 1
            over = (tick - ticks[start - p] - self.limit) / TICKS
            h, c, dd, g = self.sym[n - p]
            self.expect.append((tick + g, h, c, dd, LOOP_PENALTY + max(over, 0.0)))

    def _repeats(self):
        s = np.asarray(self.codes[-DRY_WINDOW:])
        n = len(s)
        if n <= DRY_ALLOWED:
            return []
        alive, length = np.arange(n - 1), np.zeros(n - 1, int)
        for k in range(DRY_ALLOWED + DRY_GROW):
            alive = alive[(alive >= k) & (s[alive - k] == s[n - 1 - k])] if len(alive) else alive
            if not len(alive):
                break
            length[alive] += 1
        best = {}
        last = self.ticks[-1]
        for j in np.nonzero(length >= DRY_ALLOWED)[0]:
            if self.copy and self.copy[0] <= self.ticks[len(self.ticks) - n + j] < self.copy[1]:
                continue
            h, c, d, g = self.sym[len(self.sym) - n + j + 1]
            key = (last + g, h, c, d)
            best[key] = max(best.get(key, 0.0), self.dry * DRY_BASE ** (length[j] - DRY_ALLOWED))
        return [(*key, amount) for key, amount in best.items()]

    def penalty(self, rules):
        out = [(VOCAB.note(h, c, d), amount) for h, c, d, amount in self.overused]
        if self.stale:
            self.repeats, self.stale = self._repeats(), False
        out += [(VOCAB.note(h, c, d), amount) for t, h, c, d, amount in self.repeats if rules.tick == t]
        for t, h, c, d, amount in self.expect:
            if rules.tick == t:
                out.append((VOCAB.note(h, c, d), amount))
            elif rules.tick is not None and rules.tick < t < rules.end and not rules.after_time:
                out.append((VOCAB.time0 + t - rules.t0, amount))
        return out


class Rules:

    def __init__(self, prefix_events, end_tick, swings=True, objects=OBJ_WALLS | OBJ_BOMBS | OBJ_ARCS,
                 max_loop=MAX_LOOP, behind=TICKS // 2, dry=0.0, turn=0.0, copy=None, hold=0.0, times=None,
                 double_gap=0, cell_gap=0, swing_gap=SWING_GAP, uncross=False, near_gap=0, wall_gap=0, vision_gap=0,
                 slide_gap=0, floor=(0, 0, 0), fast=(0, 0, 0), hand=(0, 0, 0), air_any=0, double_floor=0, cross=(0, 0, 0, 0), stair_gap=0):
        self.stair_gap, self.stair = stair_gap, {0: None, 1: None}
        self.cross_gap, self.cross_rate, self.pair_off, self.pair_crossed = cross
        self.notes_n = self.cross_n = 0
        self.pairs_n = self.pairs_off = self.pairs_crossed = 0
        self.double_floor = double_floor
        self.air_any = air_any
        self.end, self.swings, self.objects, self.turn, self.hold = end_tick, swings, objects, turn, hold
        self.times = None if times is None else np.asarray(times, np.int64)
        self.time_set = set() if times is None else set(self.times.tolist())
        self.behind = behind
        self.wall_gap = wall_gap
        self.double_gap, self.double = double_gap, None
        self.swing_gap = swing_gap
        self.slide_gap = slide_gap
        self.floor_rate, self.floor_min, self.floor_far = floor
        self.floor_now = False
        self.fast_cap, self.fast_gap, self.fast_span = fast[:3]
        self.air_cue = fast[3] if len(fast) > 3 else 0
        self.fast_ticks = []
        self.hand_cap, self.hand_gap, self.hand_span = hand
        self.hand_ticks = []
        self.cut_face, self.cut_tick = {0: None, 1: None}, {0: None, 1: None}
        self.uncross = uncross
        self.cell_gap, self.cell_tick = cell_gap, {}
        self.bomb_tick = {}
        self.near_gap, self.cols = near_gap, {0: None, 1: None}
        self.vision_gap, self.front_tick = vision_gap, {0: None, 1: None}
        self.swings_n = self.air_free_n = 0
        self.moments_n = self.doubles_n = 0
        self.head = {0: None, 1: None}
        self.rest = {0: None, 1: None}
        self.owe = {0: False, 1: False}
        self.loops = LoopGuard(max_loop, dry, copy)
        self.tick = None
        self.face = {0: None, 1: None}
        self.need_note = None
        self.need_dur = False
        self.swing_tick = {0: None, 1: None}
        self.air = {0: True, 1: True}
        self.cells = set()
        self.chain_cells = set()
        self.after_time = False
        self.opened = {0: False, 1: False}
        self.first_dir = {0: None, 1: None}
        self.stack = {0: 0, 1: 0}
        self.prev_moment = {0: None, 1: None}
        self.notes_now = {0: [], 1: []}
        self.prev_note = {0: NO_NOTE, 1: NO_NOTE}
        self.arc_done = {0: False, 1: False}
        self.arc_now = {0: False, 1: False}
        self.arc_prev = {0: False, 1: False}
        self.arc_head = {0: None, 1: None}
        self.chain_done = {0: False, 1: False}
        self.note_ticks, self.arc_ticks = [], []
        self.objects_now = False
        self.walls = []
        self.pending_wall = None
        self.need_time = False
        self.swing_dir = {0: None, 1: None}
        self.last_swing = {0: None, 1: None}
        self.hit = self.run_gap = self.run_from = None
        for e in prefix_events:
            if self.tick != int(e["tick"]):
                self._new_moment(int(e["tick"]))
            h, k = int(e["hand"]), int(e["kind"])
            if k == NOTE:
                self.loops.add(self.tick, h, int(e["cell"]), int(e["dir"]), check=False)
                self.notes_now[h].append(int(e["cell"]) * 9 + int(e["dir"]))
                self.opened[h] = True
                self._ahead(h, int(e["cell"]))
                if self.first_dir[h] is None:
                    self.first_dir[h] = int(e["dir"])
                if e["dir"] != 8:
                    self.swing_dir[h] = (int(e["dir"]), self.tick)
                self._cross(h, int(e["cell"]))
                self.cells.add((h, int(e["cell"])))
                self.cell_tick[int(e["cell"])] = self.tick
                self.cut_tick[h] = self.tick
                self._col(h, int(e["cell"]))
                self._stair(h, int(e["cell"]))
                self._rest(h, int(e["dir"]))
                self.stack[h] += 1
                self.note_ticks.append(self.tick)
                self._hit()
            elif k == ARC:
                self.arc_ticks.append(self.tick)
                self.arc_now[h] = True
                self.arc_head[h] = self.prev_moment[h]
            elif k == CHAIN:
                self.chain_done[h] = self.arc_done[h] = True
                self._chain(h)
            elif k == SWING:
                same = self.face[h] == bool(e["forehand"]) and not e["air"]
                self._cut_swing(h, bool(e["forehand"]), bool(e["air"]))
                self.face[h], self.air[h], self.swing_tick[h] = bool(e["forehand"]), bool(e["air"]), self.tick
                if self.swing_tick[1 - h] == self.tick:
                    self.double = self.tick
                self.first_dir[h] = None
                self._next_swing(h, bool(e["air"]) or same)
                self._swung(h, bool(e["air"]))
            elif k == WALL:
                self._add_wall(int(e["shape"]), int(e["dur"]))
            elif k == BOMB:
                self.bomb_tick[int(e["cell"])] = self.tick
                self._bomb(int(e["cell"]))
        self.loops.check()
        self.after_time = False

    def _cut_swing(self, h, forehand, air):
        if air:
            return
        if (self.hand_cap and self.prev_moment[h] is not None and self.prev_moment[h] != self.tick
                and self.tick - self.prev_moment[h] < self.hand_gap):
            self.hand_ticks.append(self.tick)
        if (self.fast_cap and self.cut_face[h] == forehand and self.cut_tick[h] is not None
                and self.tick - self.cut_tick[h] < self.fast_gap):
            self.fast_ticks.append(self.tick)
        self.cut_face[h] = forehand

    def fast_stop(self, h):
        if not self.fast_cap or self.tick is None or self.cut_tick[h] is None:
            return False
        if len(self.fast_ticks) - bisect.bisect_left(self.fast_ticks, self.tick - self.fast_span) < self.fast_cap:
            return False
        if self.times is None:
            return self.tick + 1 - self.cut_tick[h] < self.fast_gap
        j = np.searchsorted(self.times, self.tick + 1)
        return j < len(self.times) and self.times[j] - self.cut_tick[h] < self.fast_gap

    def cue_stop(self, h):
        if not self.air_cue or self.owe[h] or self.tick is None or self.cut_tick[h] is None:
            return False
        if self.times is None:
            return self.tick + 1 - self.cut_tick[h] < self.air_cue
        j = np.searchsorted(self.times, self.tick + 1)
        return j < len(self.times) and self.times[j] - self.cut_tick[h] < self.air_cue

    def hand_stop(self, h):
        if not self.hand_cap or self.prev_moment[h] is None or self.tick - self.prev_moment[h] >= self.hand_gap:
            return False
        if self.prev_moment[1 - h] is not None and self.tick - self.prev_moment[1 - h] < self.hand_gap:
            return False
        return len(self.hand_ticks) - bisect.bisect_left(self.hand_ticks, self.tick - self.hand_span) >= self.hand_cap

    def _next_swing(self, h, air):
        self.last_swing[h] = None if air else self.swing_dir[h]
        self.swing_dir[h] = None

    def turn_penalty(self):
        h = self.need_note
        if not self.turn or h is None or self.last_swing[h] is None:
            return []
        d0, t = self.last_swing[h]
        amount = self.turn / max(1.0, (self.tick - t) / TICKS)
        back = (DIR_ANGLE[d0] + 180) % 360
        dirs = [d for d in range(8) if abs((DIR_ANGLE[d] - back + 180) % 360 - 180) >= 90]
        return [(VOCAB.note(h, cell, d), amount) for cell in range(12) for d in dirs]

    def _rest(self, h, d):
        if d in DOWN_DIRS or d == 8 and self.face[h]:
            self.rest[h] = 0
        elif d in UP_DIRS or d == 8 and self.face[h] is False:
            self.rest[h] = 2
        else:
            self.rest[h] = None

    def _swung(self, h, air):
        self.swings_n += 1
        self.air_free_n += bool(air and not self.owe[h] and (self.air_any or self.times is None or self.tick in self.time_set))
        self.rest[h] = (None if self.rest[h] is None else 2 - self.rest[h]) if air else None
        self.owe[h] = False

    def _bomb(self, cell):
        for h in (0, 1):
            if (self.rest[h] is not None and cell // 4 == self.rest[h] and cell % 4 in HAND_COLS[h]
                    and not (self.swing_tick[h] == self.tick and not self.air[h])):
                self.owe[h] = True

    def late(self, h):
        return self.owe[h] and self.prev_moment[h] is not None and self.tick - self.prev_moment[h] > TICKS

    def reset_merge(self):
        if self.tick is None or self.need_note is not None or self.need_time or self.objects_now:
            return []
        return [(VOCAB.swing(h, int(self.face[h]), 0), VOCAB.swing(h, int(not self.face[h]), 0)) for h in (0, 1)
                if self.face[h] is not None and self.swing_tick[h] != self.tick and self.late(h)]

    def _ahead(self, h, cell):
        if not self.stack[h] or self.head[h] is None or self.swing_dir[h] is None:
            self.head[h] = cell
            return
        a = np.radians(DIR_ANGLE[self.swing_dir[h][0]])
        along = lambda c: c % 4 * np.sin(a) - c // 4 * np.cos(a)
        if along(cell) > along(self.head[h]):
            self.head[h] = cell

    def slide(self, h, cells, dirs):
        if self.stack[h] or self.swing_dir[h] is None or self.head[h] is None:
            return cells, dirs
        a = DIR_ANGLE[self.swing_dir[h][0]]
        return ({c for c in cells if c != self.head[h] and _turn(_move_angle(self.head[h], c), a) <= SLIDE_TURN},
                {d for d in dirs if d == 8 or _turn(DIR_ANGLE[d], a) <= SLIDE_TURN})

    def _near(self, h):
        o = 1 - h
        return bool(self.stack[o]) or (self.prev_moment[o] is not None and self.tick - self.prev_moment[o] <= self.cross_gap)

    def _cross(self, h, cell):
        if not self.cross_rate:
            return
        self.notes_n += 1
        self.cross_n += cell % 4 not in HAND_COLS[h] and self._near(h)

    def _lanes(self, h):
        return [x // 9 % 4 for x in self.notes_now[h]]

    def cross_penalty(self):
        if not self.cross_rate or self.tick is None:
            return []
        push = lambda n, k, prior, rate: max(min(CROSS_PUSH * ((n + prior * rate) / (k + prior) - rate) / 0.05, CROSS_MAX), 0.0)
        amount = push(self.cross_n, self.notes_n, CROSS_PRIOR, self.cross_rate / 10000)
        out = {}
        if amount > 0:
            for h in (0, 1):
                if self._near(h):
                    for c in CROSS_CELLS[h]:
                        for d in range(9):
                            out[VOCAB.note(h, c, d)] = amount
        if self.notes_now[0] and self.pair_off:
            off = push(self.pairs_off, self.pairs_n, PAIR_PRIOR, self.pair_off / 10000)
            crossed = push(self.pairs_crossed, self.pairs_n, PAIR_PRIOR, self.pair_crossed / 10000)
            top = max(self._lanes(0))
            for c in range(12):
                lane = c % 4
                a = (off + crossed) if lane < top else off if lane <= 1 else 0.0
                if lane == top in (0, 3):
                    a += crossed
                if a > 0:
                    for d in range(9):
                        out[VOCAB.note(1, c, d)] = out.get(VOCAB.note(1, c, d), 0.0) + a
            if top >= 2 and off > 0 and self.swing_tick[1] != self.tick:
                for f in (0, 1):
                    out[VOCAB.swing(1, f, 0)] = off
        return sorted(out.items())

    def double_penalty(self):
        if self.moments_n < DOUBLE_FROM or self.need_note is not None or self.tick is None:
            return []
        share = self.doubles_n / self.moments_n
        over = share - DOUBLE_SHARE
        under = self.double_floor / 10000 - share
        if over > 0:
            amount = min(DOUBLE_PUSH * over / 0.1, DOUBLE_MAX)
        elif under > 0:
            amount = -min(DOUBLE_FLOOR_PUSH * under / 0.05, DOUBLE_FLOOR_MAX)
        else:
            return []
        return [(VOCAB.swing(h, f, 0), amount) for h in (0, 1) if self.stack[1 - h] and not self.stack[h]
                for f in (0, 1)]

    def air_penalty(self):
        if ((self.swings_n < AIR_FROM and not self.air_any) or self.need_note is not None or self.need_time or self.objects_now
                or self.tick is None or (not self.air_any and self.times is not None and self.tick not in self.time_set)):
            return []
        rate, push, most = (self.air_any / 10000, AIR_ANY_PUSH, AIR_ANY_MAX) if self.air_any else (AIR_RATE, AIR_PUSH, AIR_MAX)
        over = self.air_free_n / max(self.swings_n, AIR_FROM) - rate
        if over <= 0:
            return []
        amount = min(push * over / 0.01, most)
        return [(VOCAB.swing(h, f, 1), amount) for h in (0, 1) if not self.owe[h] for f in (0, 1)]

    def arc_penalty(self):
        out = []
        for h in (0, 1):
            if self.arc_now[h]:
                continue
            o, p = self.arc_head[1 - h], self.prev_moment[h]
            pair = self.arc_now[1 - h] or (o is not None and p is not None and abs(p - o) <= TICKS // 4)
            a = ARC_PAIR_PEN if pair else 0.0
            if self.arc_prev[h]:
                a += ARC_CHAIN_PEN
            if self.notes_now[h] and self.prev_note[h] != NO_NOTE:
                p, c = self.prev_note[h], max(self.notes_now[h])
                a -= ARC_SHAPE[(p % 9 * 9 + c % 9) * 3 + abs(p // 9 // 4 - c // 9 // 4)]
            if a != 0.0:
                out.append((VOCAB.arc(h), a))
        return out

    def _hit(self):
        if self.hit == self.tick:
            return
        if self.hit is not None and self.tick - self.hit != self.run_gap:
            self.run_gap, self.run_from = self.tick - self.hit, self.hit
        self.hit = self.tick

    def hold_penalty(self):
        if (not self.hold or self.need_note is not None or self.need_dur or self.after_time
                or self.run_gap is None or self.run_gap > TICKS):
            return []
        over = (self.hit - self.run_from) / TICKS - HOLD_FROM
        k = self.hit + self.run_gap - self.t0
        if over < 0 or not self.tick + 1 - self.t0 <= k < self.end - self.t0:
            return []
        return [(VOCAB.time0 + k, self.hold * min(1 + over / HOLD_GROW, HOLD_MAX))]

    def begin(self, t0, tick):
        self.t0 = t0
        self._new_moment(tick)
        self.need_time = True

    def _new_moment(self, tick):
        if self.tick is not None:
            if self.pair_off and self.notes_now[0] and self.notes_now[1]:
                left, right = self._lanes(0), self._lanes(1)
                self.pairs_n += 1
                self.pairs_off += not (max(left) <= 1 and min(right) >= 2)
                self.pairs_crossed += pair_crossed(left, right)
            if self.stack[0] or self.stack[1]:
                self.moments_n += 1
                self.doubles_n += bool(self.stack[0] and self.stack[1])
            for h in (0, 1):
                if self.stack[h]:
                    self.prev_moment[h] = self.tick
                if self.notes_now[h]:
                    self.prev_note[h] = max(self.notes_now[h])
            self.arc_prev = {h: self.arc_now[h] if self.notes_now[h] else self.arc_prev[h] for h in (0, 1)}
        self.notes_now = {0: [], 1: []}
        self.tick = tick
        self.cells, self.objects_now, self.chain_cells = set(), False, set()
        self.stack, self.first_dir, self.arc_done = {0: 0, 1: 0}, {0: None, 1: None}, {0: False, 1: False}
        self.chain_done = {0: False, 1: False}
        self.arc_now = {0: False, 1: False}
        self.walls = [w for w in self.walls if w[1] + max(self.behind, self.wall_gap) > tick]

    def _add_wall(self, shape, dur):
        self.walls.append((self.tick, self.tick + dur, *WALL_CELLS[shape], WALL_HEAD[shape]))

    def _covered(self, behind=0, notes=False):
        out = set()
        for start, end, cells, lanes, _ in self.walls:
            if start <= self.tick < end:
                out |= lanes if notes else cells
            elif end <= self.tick < end + behind:
                out |= lanes
        return out

    def _free(self, behind=0, notes=False):
        out = set(range(12)) - {c for _, c in self.cells} - self.chain_cells - self._covered(behind, notes)
        if self.cell_gap:
            out -= {c for c, t in self.cell_tick.items() if 0 < self.tick - t < self.cell_gap}
            if notes:
                out -= {c for c, t in self.bomb_tick.items() if 0 < self.tick - t < self.cell_gap}
        return out

    def _tail(self, h):
        x = self.notes_now[h][0] if self.notes_now[h] else None
        return -1 if x is None else CHAIN_TAIL[x // 9][x % 9]

    def _chain(self, h):
        t = self._tail(h)
        if t >= 0:
            self.chain_cells.add(t)

    def _stair(self, h, cell):
        d = self.swing_dir[h]
        self.stair[h] = (self.tick, STAIR_CELL[cell][d[0]]) if d is not None else None

    def _col(self, h, cell):
        if cell in (5, 6):
            self.front_tick[h] = (self.tick, cell)
        if self.cols[h] is not None and self.cols[h][0] == self.tick:
            self.cols[h][1].add(cell % 4)
        else:
            self.cols[h] = (self.tick, {cell % 4})

    def _sides(self, h, cells, first=True):
        other = [c % 4 for g, c in self.cells if g == 1 - h]
        near = self.cols[1 - h]
        near = near[1] if near and self.near_gap and 0 < self.tick - near[0] < self.near_gap else None
        front = self.front_tick[1 - h]
        hidden = self.vision_gap and front is not None and 0 < self.tick - front[0] < self.vision_gap
        mine = self.front_tick[h]
        mine = mine if first and self.vision_gap and mine is not None and 0 < self.tick - mine[0] < self.vision_gap else None
        stair = self.stair[1 - h]
        stair = stair[1] if self.stair_gap and stair is not None and 0 < self.tick - stair[0] < self.stair_gap else -1
        if not other and not near and not hidden and not mine and stair < 0:
            return cells
        own = [c % 4 for g, c in self.cells if g == h]

        def fine(c):
            if hidden and (c % 4 <= 1) == (front[1] == 5):
                return False
            if mine and (c % 4 <= 1) == (mine[1] == 5):
                return False
            if c == stair:
                return False
            if near and (c % 4 >= min(near) if h == 0 else c % 4 <= max(near)):
                return False
            if not other:
                return True
            new, lo, hi = own + [c % 4], min(other), max(other)
            if min(new) < lo < max(new) or lo < min(new) < hi:
                return False
            return not self.uncross or (c % 4 <= lo if h == 0 else c % 4 >= hi)
        kept = {c for c in cells if fine(c)}
        return kept or (cells if first else kept)

    def _line(self, h, cells):
        own = [n // 9 for n in self.notes_now[h]]
        if len(own) < 2:
            return cells
        (x0, y0), (x1, y1) = (own[0] % 4, own[0] // 4), (own[1] % 4, own[1] // 4)
        return {c for c in cells if (c % 4 - x0) * (y1 - y0) == (c // 4 - y0) * (x1 - x0)}

    def _put(self, ok, h, cells, dirs, first=False, wide=None):
        other = list(self.notes_now[1 - h])
        pairs = [(c, d) for c in cells for d in dirs
                 if not any(PAIR_BAD[(c * 9 + d) * 108 + o] for o in other)]
        if first and not pairs and wide is not None:
            pairs = [(c, d) for c in wide for d in dirs if not any(PAIR_BAD[(c * 9 + d) * 108 + o] for o in other)]
        if first and not pairs:
            pairs = [(c, d) for c in cells for d in dirs]
        for c, d in pairs:
            ok[VOCAB.note(h, c, d)] = True

    def fit(self, h, dirs):
        if self.stack[h] >= MAX_STACK:
            return set()
        d0 = self.first_dir[h]
        if d0 is None or d0 == 8:
            return set(dirs)
        return {d for d in dirs if d == 8 or abs((DIR_ANGLE[d] - DIR_ANGLE[d0] + 180) % 360 - 180) <= 45}

    def between(self):
        return (self.times is not None and self.tick is not None and not self.need_time
                and self.tick not in self.time_set)

    def floor_time(self):
        if (not self.floor_rate or self.times is None or self.tick is None or self.need_time
                or not self.objects & OBJ_BOMBS or self.tick not in self.time_set
                or self.rest[0] != 0 or self.rest[1] != 0):
            return None
        j = np.searchsorted(self.times, self.tick + 1)
        if j == len(self.times) or self.times[j] >= self.end:
            return None
        b, a = int(self.times[j]), int(self.tick)
        gap = b - a
        if gap <= TICKS or gap < self.floor_min or (a * 2654435761 >> 12) & 255 >= self.floor_rate:
            return None
        if any(c in FLOOR_CELLS and a - t < FLOOR_EVERY for c, t in self.bomb_tick.items()):
            return None
        t = max(a + gap * 2 // 3, b - self.floor_far)
        t -= t % 4
        return t if a < t < b else None

    def way_on(self):
        floor = self.floor_time()
        if floor is not None:
            return VOCAB.time0 + floor - self.t0
        lo = 0 if self.tick is None else self.tick + 1 - self.t0
        j = np.searchsorted(self.times, self.t0 + max(lo, 0))
        if j < len(self.times) and self.times[j] < self.end:
            return VOCAB.time0 + int(self.times[j]) - self.t0
        return VOCAB.EOS

    def off_times(self, k):
        return (self.times is not None and VOCAB.time0 <= k < VOCAB.swing0
                and self.t0 + k - VOCAB.time0 not in self.time_set
                and self.t0 + k - VOCAB.time0 != self.floor_time())

    def snapshot(self):
        r = copy.copy(self)
        r.prev_moment, r.prev_note = dict(self.prev_moment), dict(self.prev_note)
        return r

    def mask(self):
        ok = self._mask(waive=False)
        if self.times is not None and not ok.any():
            ok = self._mask(waive=True)
        return ok

    def _mask(self, waive):
        ok = np.zeros(VOCAB.size, bool)
        if self.need_dur:
            ok[VOCAB.dur0:VOCAB.events_end] = True
            return ok
        if self.need_note is not None:
            h = self.need_note
            dirs = (FOREHAND_DIRS if self.face[h] else BACKHAND_DIRS)[h]
            if not self.opened[h]:
                dirs = dirs & OPENING_DIRS
            free = self._free(self.behind, notes=True)
            self._put(ok, h, self._sides(h, free), self.fit(h, dirs), first=True, wide=free)
            return ok
        if self.floor_now and (left := self._free() & FLOOR_CELLS):
            for cell in left:
                ok[VOCAB.bomb(cell)] = True
            return ok
        lo = 0 if self.tick is None else self.tick + 1 - self.t0
        hi = self.end - self.t0
        owed = (self.times is not None and not waive and not self.need_time and self.tick in self.time_set
                and not (self.stack[0] or self.stack[1]))
        between = self.between()
        filled = self.objects_now or self.tick in (self.swing_tick[0], self.swing_tick[1])
        if not self.after_time and not owed and not (between and not filled and not waive):
            if self.times is None:
                ok[VOCAB.time0 + max(lo, 0): VOCAB.time0 + hi] = True
                ok[VOCAB.EOS] = True
            else:
                way = self.way_on()
                if self.objects & (OBJ_BOMBS | OBJ_WALLS) and not waive:
                    stop = way - VOCAB.time0 if way != VOCAB.EOS else hi
                    if not (self.fast_stop(0) and self.fast_stop(1)):
                        ok[VOCAB.time0 + max(lo, 0): VOCAB.time0 + stop] = True
                ok[way] = True
        if self.tick is None or self.need_time:
            return ok
        free, note_free = self._free(), self._free(self.behind, notes=True)
        if owed:
            pass
        elif self.objects & OBJ_BOMBS and (self.times is None or between):
            for cell in free:
                ok[VOCAB.bomb(cell)] = True
        if self.objects & OBJ_WALLS and not owed:
            bombs = {c for h, c in self.cells if h == 2}
            notes = {c for h, c in self.cells if h != 2}
            closed = 0
            for start, end, _, _, head in self.walls if self.tick is not None else ():
                if start <= self.tick < end + self.wall_gap:
                    closed |= head
            for sh in range(tokens.N_SHAPES):
                cells, lanes = WALL_CELLS[sh]
                head = WALL_HEAD[sh]
                ok[VOCAB.wall(sh)] = not (cells & bombs or lanes & notes or head == 3 or head & ~closed & 3 and closed)
        if between and not self.objects_now:
            for h in (0, 1):
                if self.swing_tick[h] != self.tick and self.face[h] is not None and not self.fast_stop(h) and not self.cue_stop(h):
                    ok[VOCAB.swing(h, int(not self.face[h]), 1)] = True
        if self.objects_now or between:
            return ok
        if self.objects & OBJ_ARCS:
            since = self.tick - ARC_SPAN * TICKS
            room = (len(self.arc_ticks) - bisect.bisect_left(self.arc_ticks, since) + 1
                    <= ARC_CAP * (len(self.note_ticks) - bisect.bisect_left(self.note_ticks, since)))
            for h in (0, 1):
                ok[VOCAB.arc(h)] = room and self.stack[h] > 0 and self.prev_moment[h] is not None and not self.arc_done[h]
        if self.objects & OBJ_CHAINS:
            for h in (0, 1):
                ok[VOCAB.chain(h)] = (self.stack[h] == 1 and not self.chain_done[h] and bool(self.notes_now[h])
                                      and self.notes_now[h][0] % 9 != 8 and self._tail(h) in note_free)
        if not self.swings:
            for h in (0, 1):
                if not self.arc_done[h]:
                    for cell in note_free:
                        for d in self.fit(h, range(9) if self.opened[h] else OPENING_DIRS):
                            ok[VOCAB.note(h, cell, d)] = True
            return ok
        no_double = (self.double is not None and self.double != self.tick
                     and self.tick - self.double < self.double_gap)
        soon = {h: not self.stack[h] and self.prev_moment[h] is not None
                and (self.tick - self.prev_moment[h] < self.swing_gap or (not waive and self.hand_stop(h)))
                for h in (0, 1)}
        for h in (0, 1):
            if self.arc_done[h]:
                continue
            if no_double and self.swing_tick[1 - h] == self.tick or soon[h]:
                pass
            elif self.swing_tick[h] != self.tick and note_free:
                if self.face[h] is None:
                    ok[VOCAB.swing(h, 1, 0)] = True
                else:
                    f = int(not self.face[h])
                    ok[VOCAB.swing(h, f, 1)] = not self.fast_stop(h) and not self.cue_stop(h)
                    ok[VOCAB.swing(h, 1 - f if self.late(h) else f, 0)] = True
            elif self.swing_tick[h] != self.tick and self.face[h] is not None:
                ok[VOCAB.swing(h, int(not self.face[h]), 1)] = True
            late_slide = (self.slide_gap and not self.stack[h] and self.prev_moment[h] is not None
                          and self.tick - self.prev_moment[h] > self.slide_gap)
            if not self.air[h] and self.face[h] is not None and not late_slide:
                self._put(ok, h, *self.slide(h, self._line(h, self._sides(h, note_free, first=False)),
                                             self.fit(h, (FOREHAND_DIRS if self.face[h] else BACKHAND_DIRS)[h])))
        return ok

    def push(self, k):
        if VOCAB.time0 <= k < VOCAB.swing0:
            self.floor_now = self.t0 + k - VOCAB.time0 == self.floor_time()
            self._new_moment(self.t0 + k - VOCAB.time0)
            self.after_time, self.need_time = True, False
            return
        self.after_time = False
        if VOCAB.swing0 <= k < VOCAB.note0:
            j = k - VOCAB.swing0
            h = j // 4
            same = self.face[h] == bool(j // 2 % 2) and not j % 2
            self._cut_swing(h, bool(j // 2 % 2), bool(j % 2))
            self.face[h], self.air[h], self.swing_tick[h] = bool(j // 2 % 2), bool(j % 2), self.tick
            if self.swing_tick[1 - h] == self.tick:
                self.double = self.tick
            self.need_note = None if self.air[h] else h
            self.first_dir[h] = None
            self._next_swing(h, self.air[h] or same)
            self._swung(h, self.air[h])
        elif VOCAB.note0 <= k < VOCAB.note_end:
            j = k - VOCAB.note0
            h = j // 108
            self.loops.add(self.tick, h, j // 9 % 12, j % 9)
            self._cross(h, j // 9 % 12)
            self.cut_tick[h] = self.tick
            self.notes_now[h].append(j % 108)
            self.cells.add((h, j // 9 % 12))
            self.cell_tick[j // 9 % 12] = self.tick
            self._col(h, j // 9 % 12)
            self._ahead(h, j // 9 % 12)
            self._rest(h, j % 9)
            self.opened[h] = True
            self.stack[h] += 1
            if self.first_dir[h] is None:
                self.first_dir[h] = j % 9
            if j % 9 != 8:
                self.swing_dir[h] = (j % 9, self.tick)
            self._stair(h, j // 9 % 12)
            self.need_note = None
            self.note_ticks.append(self.tick)
            self._hit()
        elif VOCAB.arc0 <= k < VOCAB.bomb0:
            self.arc_done[k - VOCAB.arc0] = True
            self.arc_now[k - VOCAB.arc0] = True
            self.arc_head[k - VOCAB.arc0] = self.prev_moment[k - VOCAB.arc0]
            self.arc_ticks.append(self.tick)
        elif VOCAB.chain0 <= k < VOCAB.chain0 + 2:
            self.chain_done[k - VOCAB.chain0] = self.arc_done[k - VOCAB.chain0] = True
            self._chain(k - VOCAB.chain0)
        elif VOCAB.bomb0 <= k < VOCAB.wall0:
            self.cells.add((2, k - VOCAB.bomb0))
            self.bomb_tick[k - VOCAB.bomb0] = self.tick
            self._bomb(k - VOCAB.bomb0)
            self.objects_now = True
        elif VOCAB.wall0 <= k < VOCAB.dur0:
            self.pending_wall, self.need_dur, self.objects_now = k - VOCAB.wall0, True, True
        elif VOCAB.dur0 <= k < VOCAB.events_end:
            self._add_wall(self.pending_wall, int(tokens.DURATIONS[k - VOCAB.dur0]))
            self.need_dur = False


try:
    from . import _rules as NATIVE
except ImportError:
    NATIVE = None
NATIVE_RULES = True
_NATIVE_TABLES, _NATIVE_CONSTS = {}, {}


def native_consts():
    if not _NATIVE_TABLES:
        _NATIVE_TABLES.update(
            wall_cells=[(sorted(c), sorted(lanes)) for c, lanes in WALL_CELLS], wall_head=list(WALL_HEAD),
            arc_shape=[float(x) for x in ARC_SHAPE],
            durations=[int(d) for d in tokens.DURATIONS],
            dir_angle=[DIR_ANGLE[d] for d in range(8)],
            clash=list(PAIR_BAD),
            chain_tail=[CHAIN_TAIL[c][d] for c in range(12) for d in range(9)],
            stair_cell=[STAIR_CELL[c][d] for c in range(12) for d in range(9)],
            dir_sin=[float(np.sin(np.radians(DIR_ANGLE[d]))) for d in range(8)],
            dir_cos=[float(np.cos(np.radians(DIR_ANGLE[d]))) for d in range(8)])
    scalars = dict(
        time0=VOCAB.time0, swing0=VOCAB.swing0, note0=VOCAB.note0, arc0=VOCAB.arc0, bomb0=VOCAB.bomb0,
        wall0=VOCAB.wall0, dur0=VOCAB.dur0, events_end=VOCAB.events_end, size=VOCAB.size, eos=VOCAB.EOS,
        ticks=TICKS, kinds=(SWING, NOTE, ARC, BOMB, WALL), slide_turn=SLIDE_TURN,
        forehand=tuple(tuple(sorted(FOREHAND_DIRS[h])) for h in (0, 1)), backhand=tuple(tuple(sorted(BACKHAND_DIRS[h])) for h in (0, 1)),
        opening=tuple(sorted(OPENING_DIRS)), down=tuple(sorted(DOWN_DIRS)), up=tuple(sorted(UP_DIRS)),
        hand_cols=(HAND_COLS[0], HAND_COLS[1]), max_stack=MAX_STACK, arc_cap=float(ARC_CAP), arc_span=ARC_SPAN,
        loop_periods=LOOP_PERIODS, loop_match=float(LOOP_MATCH), loop_penalty=float(LOOP_PENALTY),
        variety_beats=VARIETY_BEATS, variety_notes=VARIETY_NOTES, variety_floor=VARIETY_FLOOR,
        variety_penalty=float(VARIETY_PENALTY), dry_base=float(DRY_BASE), dry_allowed=DRY_ALLOWED,
        dry_window=DRY_WINDOW, dry_grow=DRY_GROW, double_share=float(DOUBLE_SHARE), double_from=DOUBLE_FROM,
        double_push=float(DOUBLE_PUSH), double_max=float(DOUBLE_MAX),
        double_floor_push=float(DOUBLE_FLOOR_PUSH), double_floor_max=float(DOUBLE_FLOOR_MAX), air_rate=float(AIR_RATE),
        air_from=AIR_FROM, air_push=float(AIR_PUSH), air_max=float(AIR_MAX), air_any_push=float(AIR_ANY_PUSH), air_any_max=float(AIR_ANY_MAX), cross_prior=float(CROSS_PRIOR), pair_prior=float(PAIR_PRIOR),
        cross_push=float(CROSS_PUSH), cross_max=float(CROSS_MAX), arc_pair_pen=float(ARC_PAIR_PEN), arc_chain_pen=float(ARC_CHAIN_PEN), floor_every=FLOOR_EVERY, hold_from=float(HOLD_FROM),
        hold_grow=float(HOLD_GROW), hold_max=float(HOLD_MAX), obj_walls=OBJ_WALLS, obj_bombs=OBJ_BOMBS,
        obj_arcs=OBJ_ARCS, no_note=NO_NOTE, chain0=VOCAB.chain0, kind_chain=CHAIN, obj_chains=OBJ_CHAINS)
    key = tuple(scalars.items())
    if key not in _NATIVE_CONSTS:
        slide = [_turn(_move_angle(a, c), DIR_ANGLE[d]) <= SLIDE_TURN for a in range(12) for c in range(12) for d in range(8)]
        _NATIVE_CONSTS[key] = NATIVE.NativeConsts(dict(scalars, **_NATIVE_TABLES, slide_ok=slide))
    return _NATIVE_CONSTS[key]


def native_rules(prefix_events, end_tick, swings, objects, max_loop, behind, dry, turn, copy, hold, times,
                 double_gap, cell_gap, swing_gap, uncross, near_gap, wall_gap, vision_gap, slide_gap=0, floor=(0, 0, 0), fast=(0, 0, 0),
                 hand=(0, 0, 0), air_any=0, double_floor=0, cross=(0, 0, 0, 0), stair_gap=0):
    e = prefix_events
    return NATIVE.Rules(native_consts(), e["tick"], e["kind"], e["hand"], e["forehand"], e["air"], e["cell"],
                        e["dir"], e["shape"], e["dur"], int(end_tick), bool(swings), int(objects), int(max_loop),
                        int(behind), float(dry), float(turn), None if copy is None else (int(copy[0]), int(copy[1])),
                        float(hold), None if times is None else [int(t) for t in times], int(double_gap),
                        int(cell_gap), int(swing_gap), bool(uncross), int(near_gap), int(wall_gap), int(vision_gap),
                        int(slide_gap), *(int(x) for x in floor), *(int(x) for x in (tuple(fast) + (0,))[:4]), *(int(x) for x in hand), int(air_any),
                        int(double_floor), *(int(x) for x in cross), int(stair_gap))


GRAPHS = True


class Gate:

    def __init__(self):
        self.cond = threading.Condition()
        self.readers = self.waiting = 0
        self.recording = False

    @contextlib.contextmanager
    def reading(self):
        with self.cond:
            self.cond.wait_for(lambda: not self.recording and not self.waiting)
            self.readers += 1
        try:
            yield
        finally:
            with self.cond:
                self.readers -= 1
                self.cond.notify_all()

    @contextlib.contextmanager
    def writing(self):
        with self.cond:
            self.waiting += 1
            self.cond.wait_for(lambda: not self.recording and not self.readers)
            self.waiting -= 1
            self.recording = True
        try:
            yield
        finally:
            with self.cond:
                self.recording = False
                self.cond.notify_all()


GATE = Gate()
_pool_lock = threading.Lock()


def take_graph(model, batch, mem_len):
    with _pool_lock:
        pool = model.__dict__.setdefault("_graphs", {})
        for key in [k for k in pool if k[1] != mem_len]:
            del pool[key]
        free = pool.setdefault((batch, mem_len), [])
        if free:
            return free.pop()
    graph = GraphStep(model, batch, mem_len)
    with GATE.writing():
        graph.capture()
    return graph


TOGETHER = 0
_shared_lock = threading.Lock()


@contextlib.contextmanager
def together(n):
    global TOGETHER
    before, TOGETHER = TOGETHER, n
    try:
        yield
    finally:
        TOGETHER = before


def shared_step(model, per, mem_len):
    key = (TOGETHER, per, mem_len)
    with _shared_lock:
        steps = model.__dict__.setdefault("_shared", {})
        have = steps.get(key)
        if have is None:
            for k in [k for k, v in steps.items() if len(v.free) == v.groups]:
                del steps[k]
            have = SharedStep(model, *key)
            with GATE.writing():
                have.capture()
            steps[key] = have
        return have


def give_graph(model, graph):
    with _pool_lock:
        model.__dict__.setdefault("_graphs", {}).setdefault((graph.tok.shape[0], graph.mk[0].shape[2]), []).append(graph)


@torch.no_grad()
def sample_window(model, audio, prefixes, weights, rules, cfg, temp, top_p, dev, xtc=0.0, min_p=0.0, arc_boost=0.0,
                  hooks=(), gen=None, rng=None, dot_bias=0.0, xtc_floor=0.0, top_bias=0.0, wall_push=0.0):
    n, k = len(rules), len(prefixes) - 1
    guided = cfg != 1.0 or k > 1
    use_graph = str(dev).startswith("cuda") and GRAPHS
    with GATE.reading():
        memory = model.encode(*(torch.as_tensor(a)[None].to(dev) for a in audio))
        mem_len = memory.shape[1]
    rows = [list(p) for p in prefixes[1:] for _ in range(n)] + ([list(prefixes[0]) for _ in range(n)] if guided else [])
    start = len(rows[0])
    vocab, max_len = model.tok.weight.shape[0], model.dec_pos.shape[0]
    done = np.zeros(n, bool)
    blocked = [[] for _ in range(n)]
    eos = np.zeros(vocab, bool)
    eos[VOCAB.EOS] = True
    rng = rng or np.random
    shared = shared_step(model, len(rows), mem_len) if use_graph and TOGETHER > 1 else None
    mine = shared.take(len(rows)) if shared is not None else None
    graph = take_graph(model, len(rows), mem_len) if use_graph and mine is None else None
    try:
        with GATE.reading():
            if mine is not None:
                shared.join(mine)
            w = torch.tensor(weights, dtype=torch.float32)[:, None, None]
            w_dev = w.to(dev)
            cache, step = {}, torch.tensor(rows, device=dev)
            host = torch.zeros(len(rows), 1, dtype=torch.long)
            host = host.pin_memory() if use_graph else host

            def last():
                host.numpy()[:, 0] = [r[-1] for r in rows]
                return host.to(dev, non_blocking=True)
            first = True
            tentative = {}

            push = torch.zeros(vocab)
            push[VOCAB.wall0:VOCAB.dur0] = wall_push
            push_dev = push.to(dev)

            def guide(lg):
                if guided:
                    u = lg[k * n:]
                    lg = u + cfg * ((w if lg.device.type == "cpu" else w_dev) * (lg[:k * n].view(k, n, -1) - u)).sum(0)
                if wall_push:
                    fresh = torch.tensor([not VOCAB.dur0 <= rows[i][-1] < VOCAB.events_end for i in range(len(lg))],
                                         dtype=lg.dtype)[:, None]
                    lg = lg + (push if lg.device.type == "cpu" else push_dev) * fresh.to(lg.device)
                return lg

            def launch():
                if mine is not None:
                    if first:
                        lg = guide(shared.prefill(mine, memory, step).float().cpu())
                        return lambda: lg
                    turn = shared.ask(mine, [r[-1] for r in rows], len(rows[0]) - 1)
                    return lambda: guide(shared.result(mine, turn))
                if graph is None:
                    lg = model.decode_step(memory, step, cache).float()
                else:
                    lg = (graph.prefill(memory, step) if first else graph.step(step)).float().clone()
                lg = guide(lg)
                return lambda: lg.cpu()

            def logits():
                return launch()()

            native = NATIVE is not None and isinstance(rules[0], NATIVE.Rules)

            def prep():
                if native:
                    return NATIVE.prep(rules, done.tolist(), vocab)
                allowed = torch.from_numpy(np.stack([eos if done[i] else r.mask()[:vocab] for i, r in enumerate(rules)]))
                pen = [(i, tok, amount) for i, r in enumerate(rules) if not done[i]
                       for tok, amount in r.loops.penalty(r) + r.turn_penalty() + r.hold_penalty() + r.double_penalty() + r.air_penalty() + r.arc_penalty()
                       + r.cross_penalty()]
                return allowed, pen, [r.reset_merge() for r in rules]

            def draw_python(lg, prepped):
                allowed, pen, merges = prepped
                bp = (torch.softmax(lg / temp, -1) * ~allowed).sum(1).tolist()
                pa = torch.softmax(lg / temp, -1)[:, VOCAB.arc0:VOCAB.arc0 + 2].sum(1) if arc_boost or ARC_LOG is not None else None
                if arc_boost:
                    near = pa >= ARC_MIN_P if arc_boost > 0 else torch.ones_like(pa, dtype=torch.bool)
                    lg[near, VOCAB.arc0:VOCAB.arc0 + 2] += arc_boost
                if dot_bias:
                    lg[:, VOCAB.note0 + 8:VOCAB.note0 + 24 * 9:9] -= dot_bias
                if top_bias:
                    lg[:, TOP_NOTES] -= top_bias
                if pen:
                    ri, ti, amt = zip(*pen)
                    lg.index_put_((torch.tensor(ri), torch.tensor(ti)), -torch.tensor(amt, dtype=lg.dtype), accumulate=True)
                for hook in hooks:
                    hook(lg, rules)
                for i, r in enumerate(rules):
                    for to, fr in merges[i]:
                        lg[i, to] = torch.logsumexp(lg[i, [to, fr]], 0)
                    if not done[i] and r.times is not None and r.tick is not None:
                        way = r.way_on()
                        if allowed[i, way]:
                            on = torch.cat([lg[i, VOCAB.time0:VOCAB.swing0], lg[i, VOCAB.EOS:VOCAB.EOS + 1]])
                            shut = ~torch.cat([allowed[i, VOCAB.time0:VOCAB.swing0], allowed[i, VOCAB.EOS:VOCAB.EOS + 1]])
                            lg[i, way] = torch.logsumexp(torch.cat([lg[i, way:way + 1], on[shut]]), 0)
                lg[~allowed] = -float("inf")
                pr = torch.softmax(lg / temp, -1)
                if xtc > 0:
                    keep = set().union(*(getattr(h, "copying", ()) for h in hooks))
                    for i, r in enumerate(rules):
                        if not done[i] and r.need_note is not None and i not in keep and rng.random() < xtc:
                            top = torch.nonzero(pr[i] >= XTC_THRESHOLD)[:, 0]
                            if len(top) >= 2:
                                pr[i, top[pr[i, top] > pr[i, top].min()]] = 0
                                if xtc_floor:
                                    pr[i, pr[i] < xtc_floor] = 0
                grouped = WALL_GROUP and min_p <= 0
                if grouped:
                    pr = group_top_p(pr, top_p, VOCAB.wall0, VOCAB.dur0)
                sp, si = torch.sort(pr, -1, descending=True)
                if min_p > 0:
                    sp[sp < min_p * sp[:, :1]] = 0
                elif not grouped:
                    sp[torch.cumsum(sp, -1) - sp >= top_p] = 0
                cum = torch.cumsum(sp, -1)
                pick = torch.searchsorted(cum, torch.rand(len(cum), 1, generator=gen) * cum[:, -1:]).clamp_(max=cum.shape[1] - 1)
                ks = si.gather(1, pick)[:, 0].tolist()
                if ARC_LOG is not None:
                    ARC_LOG.extend((float(pa[i]), VOCAB.arc0 <= k < VOCAB.arc0 + 2) for i, k in enumerate(ks)
                                   if not done[i] and bool(allowed[i, VOCAB.arc0:VOCAB.arc0 + 2].any()))
                return ks, bp

            while len(rows[0]) < max_len and not done.all():
                pending = launch()
                first = False
                early = None if tentative else prep()
                lg = pending()
                if tentative:
                    p = torch.softmax(lg / temp, -1)
                    air = torch.zeros(len(p))
                    for i in tentative:
                        air[i] = (p[i, VOCAB.swing0 + 1:VOCAB.note0:2]
                                  * torch.as_tensor(rules[i].mask()[VOCAB.swing0 + 1:VOCAB.note0:2], dtype=p.dtype)).sum()
                    obj = ((p[:, VOCAB.bomb0:VOCAB.dur0].sum(1) + air) / p[:, VOCAB.swing0:VOCAB.events_end].sum(1)).tolist()
                    back = [i for i in tentative if rng.random() >= obj[i]]
                    for i in back:
                        rules[i] = tentative[i]
                        t = rules[i].way_on()
                        if t == VOCAB.EOS:
                            done[i] = True
                        else:
                            rules[i].push(t)
                        for j in range(i, len(rows), n):
                            rows[j][-1] = t
                    tentative = {}
                    if back:
                        step = last() if mine is None else None
                        if mine is not None:
                            pass
                        elif graph is None:
                            for c in (v for key, v in cache.items() if isinstance(key, int)):
                                c["k"], c["v"] = c["k"][:, :, :-1], c["v"][:, :, :-1]
                            cache["len"] -= 1
                        else:
                            graph.len -= 1
                        lg = logits()
                if native:
                    st, a = early or prep(), lg.numpy()
                    bp = NATIVE.adjust(st, a, temp, arc_boost, ARC_MIN_P, dot_bias, top_bias, VOCAB.note0, VOCAB.arc0)
                    for hook in hooks:
                        hook(lg, rules)
                    keep = set().union(*(getattr(h, "copying", ()) for h in hooks))
                    cut = [xtc > 0 and not done[i] and r.need_note is not None and i not in keep and rng.random() < xtc
                           for i, r in enumerate(rules)]
                    ks = NATIVE.finish(st, a, temp, top_p, min_p, torch.rand(len(rules), generator=gen).tolist(),
                                       cut, XTC_THRESHOLD, xtc_floor, VOCAB.time0, VOCAB.swing0, VOCAB.EOS,
                                       *((VOCAB.wall0, VOCAB.dur0) if WALL_GROUP else ()))
                else:
                    ks, bp = draw_python(lg, early or prep())
                for i, t in enumerate(ks):
                    if not done[i]:
                        blocked[i].append(bp[i])
                        if t == VOCAB.EOS:
                            done[i] = True
                        else:
                            r = rules[i]
                            if r.off_times(t):
                                tentative[i] = r.snapshot()
                            r.push(t)
                    for j in range(i, len(rows), n):
                        rows[j].append(t)
                step = last() if mine is None else None
            new = []
            for i in range(n):
                t = rows[i][start:]
                new.append(t[:t.index(VOCAB.EOS)] if VOCAB.EOS in t else t)
            return new, blocked
    finally:
        if mine is not None:
            shared.give(mine)
        if graph is not None:
            give_graph(model, graph)


def window_activity(logmel, fps, beat_times, offset, spans):
    flux = np.maximum(np.diff(logmel.astype(np.float32), axis=0), 0).sum(1)
    sec = beat_to_sec(np.asarray(spans, np.float64).ravel() + offset, beat_times).reshape(-1, 2)
    f = np.clip((sec * fps).astype(int), 0, len(flux))
    act = np.array([flux[a:b].mean() if b > a else 0.0 for a, b in f])
    return act / max(np.median(act), 1e-6), sec[:, 1] - sec[:, 0]


def song_mel(y, sr):
    import librosa
    y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    mel = librosa.feature.melspectrogram(y=y, sr=22050, n_fft=1024, hop_length=256, n_mels=80)
    return librosa.power_to_db(mel, ref=np.max).T.astype(np.float16), 22050 / 256


TAIL_DB, TAIL_GRACE = 20.0, 1.0
FADE_DB, FADE_SECS, FADE_GRACE, FADE_BEND = 8.0, (1.5, 8.0), 0.5, 2.5


def song_end(logmel, fps):
    from scipy.ndimage import uniform_filter1d
    power = (10 ** (np.asarray(logmel, np.float32) / 10)).sum(1)
    db = uniform_filter1d(10 * np.log10(power + 1e-10), max(int(fps), 1))
    usual = np.percentile(db, 75)
    loud = np.flatnonzero(db >= usual - TAIL_DB)
    if not len(loud):
        return len(db) / fps + TAIL_GRACE
    full = np.flatnonzero(db >= usual - FADE_DB)[-1]
    if FADE_SECS[0] <= (loud[-1] - full) / fps <= FADE_SECS[1]:
        fall = db[full:loud[-1] + 1]
        if np.abs(fall - np.linspace(fall[0], fall[-1], len(fall))).max() <= FADE_BEND:
            return full / fps + FADE_GRACE
    return loud[-1] / fps + TAIL_GRACE


def song_start(logmel, fps):
    from scipy.ndimage import uniform_filter1d
    power = (10 ** (np.asarray(logmel, np.float32) / 10)).sum(1)
    db = uniform_filter1d(10 * np.log10(power + 1e-10), max(int(fps), 1))
    loud = np.flatnonzero(db >= np.percentile(db, 75) - TAIL_DB)
    return (loud[0] if len(loud) else 0) / fps


def read_checkpoint(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return dict(json.loads(path.with_suffix(".json").read_text()), model=load_file(path))
    return torch.load(path, map_location="cpu")


STEP_BF16 = True


def load_model(path, dev="cuda"):
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = read_checkpoint(path)
    a = ck["args"]
    vocab, max_tokens = ck["model"]["tok.weight"].shape[0], ck["model"]["dec_pos"].shape[0]
    model = Generator(vocab, d=a["d"], enc_layers=a["layers"], dec_layers=a["layers"], heads=a["d"] // 64,
                      conv_blocks=a.get("conv_blocks", 0), global_cond=a.get("global_cond", False),
                      max_tokens=max_tokens, memory=a.get("memory", False), mem_align=a.get("mem_align", False),
                      per_beat=a.get("per_beat", 12), hits=a.get("hits", False), pattern=a.get("pattern", False),
                      tempo=a.get("tempo", False))
    model.load_state_dict(ck["model"])
    model.controls = vocab >= VOCAB.controls_end
    model.plan = vocab >= VOCAB.plan_end and a.get("plan", True)
    model.chains = bool(a.get("chains"))
    model.amounts = bool(a.get("amounts"))
    model.amount_edges = ck.get("amount_edges")
    model.planner = None
    model.mappers = ck.get("mappers", [])
    model.dot_boost = float(ck.get("dot_boost", 0.0))
    model.dot_low = ck.get("dot_low")
    model.swings = not a.get("no_swings", False)
    model = model.to(dev).eval()
    if STEP_BF16 and str(dev).startswith("cuda"):
        model.half_steps()
    return model


def generate(model, logmel, fps, beat_times, offset, n_beats, stars, cfg=1.5, temp=0.9, top_p=0.95,
             dev="cuda", log=None, candidates=1, controls=None, styles=None, max_loop=MAX_LOOP, dry=0.0, xtc=0.0,
             min_p=0.0, arc_boost=0.0, arc_rate=0.0, walls=None, hooks=(), gen=None, rng=None, progress=None,
             turn=TURN_PENALTY, turn_rate=TURN_RATE, typical_ratings=True, music_fit=False, off_grid=0.0, repeat=0.0,
             copy_notes=0.0, steady=True, use_plan=True, plan_cfg=PLAN_CFG, hold=HOLD, times=None, floor=None, top=None, fast=None,
             pattern=None):
    steer = {}
    if gen is not None and gen.device.type != "cpu":
        gen = torch.Generator().manual_seed(gen.initial_seed())
    plan_nps = None
    if getattr(model, "controls", False):
        c = dict(controls or {})
        if c.get("mapper") is not None:
            name = c["mapper"].strip().lower()
            if name not in model.mappers:
                raise ValueError(f"unknown mapper {c['mapper']!r}; the model knows: {', '.join(model.mappers)}")
            c["mapper"] = model.mappers.index(name)
        c.setdefault("objects", OBJ_WALLS | OBJ_BOMBS | OBJ_ARCS)
        asked = [s for s, w in (styles or {}).items() if w > 0]
        style = asked[0] if len(asked) == 1 else None
        if typical_ratings and stars is not None:
            for k, v in typical_ratings_for(stars, style, typical_ratings == "all").items():
                if c.get(k) is None:
                    c[k] = v
        cond = {f: c.get(f) for f in tokens.COND_FIELDS}
        cond["stars"] = stars
        if getattr(model, "plan", False):
            cond["wnps"] = None
        amounts = None
        if getattr(model, "amounts", False):
            asked_amounts, bits = dict(c.get("amounts") or {}), dict(walls=OBJ_WALLS, bombs=OBJ_BOMBS, arcs=OBJ_ARCS)
            amounts = {f: asked_amounts.get(f, 2 if cond["objects"] & bits.get(f, 0) else 0) for f in tokens.AMOUNT_FIELDS}
            for f, bit in bits.items():
                if amounts[f] == 0:
                    cond["objects"] &= ~bit
            cond["amounts"] = amounts
        blend = {s: w / sum(styles.values()) for s, w in styles.items() if w > 0} if styles else {None: 1.0}
        conds = [dict(cond, style=s) for s in blend]
        weights, objects = list(blend.values()), cond["objects"]
        if getattr(model, "chains", False) and (amounts or {}).get("chains"):
            objects |= OBJ_CHAINS
        edges = getattr(model, "amount_edges", None)
        if amounts and edges and stars is not None:
            steer = {f: amount_target(edges[f], stars, amounts[f]) for f in ("arcs", "chains")
                     if f in asked_amounts and amounts.get(f) and f in edges
                     and (f != "chains" or getattr(model, "chains", False))}
        uncond = VOCAB.none_like(cond)
    else:
        conds, weights, objects, uncond = [stars], [1.0], 0, None
    ev, blocked = np.zeros(0, tokens.EVENT_DTYPE), []
    make_rules = native_rules if NATIVE_RULES and NATIVE is not None else Rules
    target = c.get("nps") if getattr(model, "controls", False) else None
    first_sec = None
    cap_stars = stars if stars is not None else BOMB_CAP_STARS[-1]
    bomb_cap = int(np.interp(cap_stars, BOMB_CAP_STARS, BOMB_CAP))
    cell_cap = int(np.interp(cap_stars, BOMB_CAP_STARS, BOMB_CELL_CAP))
    ov, bar = song_overview(logmel, fps, beat_times, offset)
    behind = behind_wall_ticks((c.get("njs") if getattr(model, "controls", False) else None) or 18.0, beat_times)
    double_gap, cell_gap, near_gap = double_gap_ticks(beat_times), cell_gap_ticks(beat_times), near_gap_ticks(beat_times)
    vision_gap = vision_gap_ticks(beat_times, stars)
    stair_gap = stair_gap_ticks(beat_times)
    wall_gap = wall_switch_ticks(beat_times)
    swing_gap = swing_gap_ticks(beat_times, stars)
    slide_gap = slide_gap_ticks(beat_times)
    floor_row = floor_args(beat_times, stars)
    fast_row = fast_args(beat_times, stars if fast is None else fast)
    hand_row = hand_args(beat_times, stars if fast is None else fast)
    hand_per_min = hand_budget(stars if fast is None else fast)
    air_any = int(round(AIR_ANY_RATE * 10000)) if stars is not None and stars >= AIR_ANY_STARS else 0
    double_floor = int(round(np.interp(stars, DOUBLE_FLOOR_STARS, DOUBLE_FLOOR) * 10000)) if stars is not None and DOUBLE_FLOOR_PUSH else 0
    uncross = stars is not None and stars < UNCROSS_STARS
    cross = cross_args(beat_times, stars)
    swings = getattr(model, "swings", True)
    last_note = 0
    flux = song_flux(logmel) if music_fit or off_grid else None
    families = {}
    starts = range(1 - CONTEXT, n_beats - 2, WINDOW)
    act, _ = window_activity(logmel, fps, beat_times, offset,
                             [(b + CONTEXT, min(b + CONTEXT + WINDOW, n_beats - 2)) for b in starts])
    rates = []
    wall_goal = wall_rate(stars) if walls is None else float(walls)
    steer_walls = bool(objects & OBJ_WALLS) and wall_goal > 0 and getattr(model, "controls", False)
    for w, b in enumerate(starts):
        t0, new0 = b * TICKS, (b + CONTEXT) * TICKS
        end = min(t0 + (CONTEXT + WINDOW) * TICKS, (n_beats - 2) * TICKS)
        pb = getattr(model, "per_beat", 12)
        audio = (beat_mel(logmel, fps, beat_times, b + offset, n=(CONTEXT + WINDOW + AHEAD) * pb, per_beat=pb), ov,
                 overview_rel(bar, b))
        have = ev["tick"][ev["kind"] == NOTE]
        lo = int(have.min()) // TICKS if len(have) else None
        if getattr(model, "memory", False):
            audio += memory_input(ev, lo, b, logmel, fps, beat_times, offset, pb)
        if getattr(model, "hits", False):
            audio += (hit_roll(times, t0),)
        if getattr(model, "pattern", False):
            audio += (pattern_levels.roll(*(pattern or (0, None)), t0, HIT_SLOTS, SLOT_TICKS),)
        if getattr(model, "tempo", False):
            audio += (tempo_roll(beat_times, offset, t0),)
        copy = None
        if dry and lo is not None:
            m, sim = memory_match(lo, b, logmel, fps, beat_times, offset)
            copy = (m * TICKS, (m + MEM_BEATS) * TICKS) if m is not None and sim >= REPEAT_SIM[1] else None
        turn_now = turn if turn and off_flow_rate(ev) > turn_rate else 0.0
        window_hooks = tuple(hooks) + ((off_grid_hook(t0, flux, fps, beat_times, offset, off_grid, "cpu"),) if off_grid else ())
        rep = repeat_hook(ev, b, logmel, fps, beat_times, offset, repeat, "cpu", families) if repeat else None
        window_hooks += (rep,) if rep else ()
        cp = copy_hook(ev, b, logmel, fps, beat_times, offset, copy_notes) if copy_notes else None
        window_hooks += (cp,) if cp else ()
        if "chains" in steer:
            window_hooks += (chain_hook(amount_push(int(np.sum(ev["kind"] == CHAIN)), int(np.sum(ev["kind"] == NOTE)),
                                                    steer["chains"]), temp),)
        planned = None if plan_nps is None else plan_nps(new0, end, beat_times, offset)
        wconds, wweights = ([dict(c, wnps=planned) for c in conds], weights) if getattr(model, "plan", False) else (conds, weights)
        if planned is not None and plan_cfg:
            wconds = wconds + [dict(c, wnps=None) for c in conds]
            wweights = [x * (1 + plan_cfg) for x in weights] + [-x * plan_cfg for x in weights]

        floor_now = floor_row
        if floor_row[0]:
            fb = ev[ev["kind"] == BOMB]
            ticks, counts = np.unique(fb["tick"], return_counts=True)
            rows = sum(1 for t, n in zip(ticks, counts) if n >= 3 and np.all(fb["cell"][fb["tick"] == t] // 4 == 0))
            have = ev["tick"][ev["kind"] == NOTE]
            begin = (int(have.min()) if len(have) else new0) / TICKS
            minutes = max(np.diff(beat_to_sec(np.array([begin, new0 / TICKS]) + offset, beat_times))[0], 0.0) / 60
            if rows >= FLOOR_GRACE + FLOOR_PER_MIN * minutes:
                floor_now = (0,) + tuple(floor_row[1:])
        hand_now = hand_row
        if hand_row[0] and np.isfinite(hand_per_min):
            have = ev["tick"][ev["kind"] == NOTE]
            begin = (int(have.min()) if len(have) else new0) / TICKS
            minutes = max(np.diff(beat_to_sec(np.array([begin, new0 / TICKS]) + offset, beat_times))[0], 0.0) / 60
            if fast_hand_count(ev, hand_row[1]) >= HAND_GRACE + hand_per_min * minutes:
                hand_now = (1, hand_row[1], end + 1)
        wall_now = 0.0
        if steer_walls:
            have = ev["tick"][ev["kind"] == NOTE]
            begin = (int(have.min()) if len(have) else new0) / TICKS
            minutes = max(np.diff(beat_to_sec(np.array([begin, new0 / TICKS]) + offset, beat_times))[0], 0.0) / 60
            wall_now = wall_push(int(np.sum(ev["kind"] == WALL)), minutes, wall_goal)

        def draw(hide_objects, allow=objects):
            prev = ev[(ev["tick"] >= t0) & (ev["tick"] < new0)]
            if hide_objects:
                prev = prev[(prev["kind"] != WALL) & (prev["kind"] != BOMB)]
            prefixes = [tokens.encode(prev, t0, c, beats=CONTEXT)[:-1] for c in [uncond] + wconds]
            rules = []
            for _ in range(candidates):
                r = make_rules(ev, end, swings, allow, max_loop, behind, dry, turn_now, copy, hold, times,
                               double_gap, cell_gap, swing_gap, uncross, near_gap, wall_gap, vision_gap, slide_gap, floor_now, fast_row, hand_now, air_any,
                               double_floor, cross, stair_gap)
                r.begin(t0, new0 - 1)
                rules.append(r)
            boost = arc_boost
            if arc_rate > 0:
                under = np.sum(ev["kind"] == ARC) < arc_rate * max(np.sum(ev["kind"] == NOTE), 1)
                boost = ARC_PUSH if under else 0.0
            if "arcs" in steer:
                boost = amount_push(int(np.sum(ev["kind"] == ARC)), int(np.sum(ev["kind"] == NOTE)), steer["arcs"])
            new, bl = sample_window(model, audio, prefixes, wweights, rules, cfg, temp, top_p, dev, xtc, min_p, boost,
                                    window_hooks, gen, rng, dot_bias=dot_bias(temp, stars, getattr(model, "dot_boost", 0.0), getattr(model, "dot_low", None)),
                                    xtc_floor=xtc_floor(stars) if floor is None else floor,
                                    top_bias=top_bias(stars) if top is None else top, wall_push=wall_now)
            got = [tokens.decode(prefixes[1] + t, t0) for t in new]
            return [g[g["tick"] >= new0] for g in got], bl

        def gap(g):
            ticks = g["tick"][g["kind"] == NOTE]
            return (ticks.min() if len(ticks) else end) - last_note

        limit = (MAX_GAP if first_sec is not None else MAX_INTRO) * TICKS
        quiet = ev[(ev["tick"] > last_note) & (ev["tick"] < new0)]
        if first_sec is not None and np.sum(quiet["kind"] == BOMB) >= BOMB_GAP_RATE * (new0 - last_note) / TICKS:
            limit = min(limit, BOMB_GAP * TICKS)

        got, bl = draw(False)
        note = " [turns]" if turn_now else ""
        if objects & (OBJ_WALLS | OBJ_BOMBS) and all(gap(g) > limit for g in got):
            got, bl = draw(True)
            note = " [gap: redrawn without the lookback walls and bombs]"
        beats = (end - new0) / TICKS
        if planned is not None:
            sec = np.diff(beat_to_sec(np.array([new0, end]) / TICKS + offset, beat_times))[0]
            level = DIP * planned * sec if steady and first_sec is not None else 0
            level = level if level >= FEW_NOTES else 0
        else:
            level = np.median(rates) * DIP * beats if steady and len(rates) >= STEADY_AFTER and act[w] >= BUSY else 0
        held = (lambda g: np.sum(g["kind"] == NOTE)) if planned is not None else hits
        tries = 0
        while level and tries < DIP_TRIES and max(held(g) for g in got) < level:
            more, more_bl = draw(False)
            got, bl, tries = got + more, list(bl) + list(more_bl), tries + 1
        note += f" [dip: {tries} more draws]" if tries else ""
        counts = np.array([np.sum(g["kind"] == NOTE) for g in got])
        walls = np.array([np.sum(g["kind"] == WALL) for g in got])
        bombs = np.array([np.sum(g["kind"] == BOMB) for g in got])
        have_b, have_n = np.sum(ev["kind"] == BOMB), np.sum(ev["kind"] == NOTE)
        stacked = np.array([cell_bombs(g).max() for g in got])
        bomb_ok = ((bombs <= bomb_cap) & (stacked <= cell_cap)
                   & (have_b + bombs <= BOMB_RATIO * (have_n + counts) + bomb_cap))
        if not bomb_ok.any():
            got, bl = draw(False, objects & ~OBJ_BOMBS)
            note += " [bombs: redrawn without]"
            counts = np.array([np.sum(g["kind"] == NOTE) for g in got])
            walls = np.array([np.sum(g["kind"] == WALL) for g in got])
            bombs = stacked = np.zeros(len(got), int); bomb_ok = np.ones(len(got), bool)
        ok = [i for i, g in enumerate(got) if gap(g) <= limit] or list(range(len(got)))
        gap_k = ok[pick_candidate(counts[ok])]
        if len(ok) < len(got) and gap_k != pick_candidate(counts):
            note += " [gap: passed over an empty candidate]"
        few = (counts < FEW_NOTES) & (np.sum(counts >= FEW_NOTES) * 2 > len(got))
        bad = few.astype(int) + (walls > WALL_CAP) + ~bomb_ok
        ok = [i for i in ok if bad[i] == bad[ok].min()]
        if level:
            ok = [i for i in ok if held(got[i]) >= level] or ok
        k = ok[pick_candidate(counts[ok])]
        if music_fit and len(ok) > 1:
            moments = np.array([len(np.unique(g["tick"][g["kind"] == NOTE])) for g in got])
            near = [i for i in ok if all(np.median(x[ok]) / 1.25 <= x[i] <= np.median(x[ok]) * 1.25
                                         or abs(x[i] - np.median(x[ok])) <= 2 for x in (counts, moments))]
            if len(near) > 1:
                k = max(near, key=lambda i: hit_strength(got[i], flux, fps, beat_times, offset))
        if target and first_sec is not None:
            med = np.median(counts[ok])
            near = [i for i in ok if med / 1.25 <= counts[i] <= med * 1.25 or abs(counts[i] - med) <= 2] or ok
            span = beat_to_sec(np.array([end / TICKS + offset]), beat_times)[0] - first_sec
            have = np.sum(ev["kind"] == NOTE)
            k = near[int(np.argmin([abs(have + counts[i] - target * span) for i in near]))]
        if k != gap_k and "[gap" not in note:
            note += " [guard]"
        if walls[k] > WALL_CAP:
            g = got[k]
            got[k] = g[(g["kind"] != WALL) | (np.cumsum(g["kind"] == WALL) <= WALL_CAP)]
            note += f" [walls cut to {WALL_CAP}]"
        if bombs[k] > bomb_cap:
            g = got[k]
            got[k] = g[(g["kind"] != BOMB) | (np.cumsum(g["kind"] == BOMB) <= bomb_cap)]
            note += f" [bombs cut to {bomb_cap}]"
        if stacked[k] > cell_cap:
            g = got[k]
            nth = np.zeros(len(g), int)
            for cell in np.unique(g["cell"][g["kind"] == BOMB]):
                m = (g["kind"] == BOMB) & (g["cell"] == cell)
                nth[m] = np.arange(1, m.sum() + 1)
            got[k] = g[nth <= cell_cap]
            note += f" [bombs cut to {cell_cap} per cell]"
        g = got[k]
        bt_ = g["tick"][g["kind"] == BOMB]
        if len(bt_) and np.bincount(bt_ - bt_.min()).max() > BOMBS_AT_ONCE:
            keep = np.ones(len(g), bool)
            for t in np.unique(bt_):
                m = np.nonzero((g["kind"] == BOMB) & (g["tick"] == t))[0]
                if len(m) > BOMBS_AT_ONCE:
                    keep[m[np.argsort(g["cell"][m], kind="stable")[BOMBS_AT_ONCE:]]] = False
            got[k] = g[keep]
            note += f" [bombs cut to {BOMBS_AT_ONCE} at once]"
        ev = np.concatenate([ev, got[k]])
        blocked += bl[k]
        if counts[k] >= FEW_NOTES:
            rates.append(hits(got[k]) / ((end - new0) / TICKS))
        if counts[k]:
            last_note = int(got[k]["tick"][got[k]["kind"] == NOTE].max())
            if first_sec is None:
                first_sec = beat_to_sec(np.array([got[k]["tick"][got[k]["kind"] == NOTE].min() / TICKS + offset]), beat_times)[0]
        if log:
            log(f"beat {b + CONTEXT:4d}-{b + CONTEXT + WINDOW:4d}: {counts[k]} notes"
                + (f" (candidates {' '.join(map(str, counts))})" if candidates > 1 else "")
                + f", walls {walls[k]} ({' '.join(map(str, walls))})" + note)
        if progress:
            progress(min(b + CONTEXT + WINDOW, n_beats))
    return ev, np.array(blocked)


def song_flux(logmel):
    m = logmel.astype(np.float32)
    f = np.maximum(np.diff(m, axis=0), 0).sum(1)
    f = (f - f.mean()) / (f.std() + 1e-6)
    f = np.max([np.roll(f, d) for d in (-2, -1, 0, 1, 2)], 0)
    return f - f.mean()


def hit_strength(events, flux, fps, beat_times, offset):
    ticks = np.unique(events["tick"][events["kind"] == NOTE])
    f = np.round(beat_to_sec(ticks / TICKS + offset, beat_times) * fps).astype(int) - 1
    return float(flux[f[(f >= 0) & (f < len(flux))]].sum())


OFF_GRID_HIT = 1.0


def off_grid_hook(t0, flux, fps, beat_times, offset, amount, dev):
    ticks = t0 + np.arange(VOCAB.swing0 - VOCAB.time0)
    f = np.round(beat_to_sec(ticks / TICKS + offset, beat_times) * fps).astype(int) - 1
    weak = flux[np.clip(f, 0, len(flux) - 1)] < OFF_GRID_HIT
    bias = torch.zeros(VOCAB.size, device=dev)
    bias[VOCAB.time0:VOCAB.swing0] = torch.from_numpy(((ticks % (TICKS // 16) != 0) & weak) * float(amount)).to(dev)

    def hook(lg, rules):
        lg -= bias[:lg.shape[1]]
    return hook


REPEAT_FAMILY = (0.05, 0.85)
STRAIGHT, TRIPLET = 0, 1


COPY_BLOCK = 8
def copy_hook(ev, b, logmel, fps, beat_times, offset, amount):
    have = ev["tick"][ev["kind"] == NOTE]
    if not len(have):
        return None
    start, lo = b + CONTEXT, int(have.min()) // TICKS
    first = min(lo, b)
    prints = beat_prints(logmel, fps, beat_times, offset, first, start + WINDOW - COPY_BLOCK + MEM_BEATS - first)
    swings, notes, push = {}, {}, {}
    for s0 in range(start, start + WINDOW, COPY_BLOCK):
        m, sim = best_match(prints, first, s0, lo)
        w = float(np.clip((sim - REPEAT_SIM[0]) / (REPEAT_SIM[1] - REPEAT_SIM[0]), 0, 1))
        if m is None or w == 0:
            continue
        shift = (s0 - m) * TICKS
        old = ev[(ev["tick"] >= m * TICKS) & (ev["tick"] < (m + COPY_BLOCK) * TICKS)]
        for e in old:
            t, h = int(e["tick"]) + shift, int(e["hand"])
            if e["kind"] == SWING:
                swings.setdefault(t, []).append(VOCAB.swing(h, int(e["forehand"]), int(e["air"])) - VOCAB.swing0)
                push[t] = amount * w
            elif e["kind"] == NOTE:
                notes.setdefault(t, {}).setdefault(h, []).append(VOCAB.note(h, int(e["cell"]), int(e["dir"])))
    if not notes:
        return None
    lo_t, hi_t = start * TICKS, (start + WINDOW) * TICKS
    swing_bias = {t: torch.full((8,), -push[t]).index_fill_(0, torch.tensor(sw), push[t]) for t, sw in swings.items()}

    def hook(lg, rules):
        hook.copying = set()
        for i, r in enumerate(rules):
            t = r.tick
            if t is None or not lo_t <= t < hi_t or r.need_dur or t not in swing_bias:
                continue
            hook.copying.add(i)
            h = r.need_note
            if h is not None:
                if h in notes.get(t, {}):
                    lg[i, notes[t][h]] += push[t]
            else:
                lg[i, VOCAB.swing0:VOCAB.swing0 + 8] += swing_bias[t]
                more = [x for v in notes.get(t, {}).values() for x in v]
                if more:
                    lg[i, more] += push[t]
    hook.copying = set()
    return hook


def repeat_hook(ev, b, logmel, fps, beat_times, offset, amount, dev, families):
    have = ev["tick"][ev["kind"] == NOTE]
    if not len(have):
        return None
    start, lo = b + CONTEXT, int(have.min()) // TICKS
    first = min(lo, b)
    m, sim = best_match(beat_prints(logmel, fps, beat_times, offset, first, start + MEM_BEATS - first), first, start, lo)
    w = float(np.clip((sim - REPEAT_SIM[0]) / (REPEAT_SIM[1] - REPEAT_SIM[0]), 0, 1))
    if m is None or w == 0:
        return None
    mid = m + MEM_BEATS // 2
    fam = next((f for s0, f in families.items() if s0 <= mid < s0 + WINDOW), None)
    if fam is None:
        ph = np.unique(have[(have >= m * TICKS) & (have < (m + MEM_BEATS) * TICKS)]) % TICKS
        triplet = ph % (TICKS // 16) != 0
        straight = (ph % (TICKS // 16) == 0) & (ph % (TICKS // 2) != 0)
        if len(ph) >= 8 and triplet.mean() <= REPEAT_FAMILY[0]:
            fam = STRAIGHT
        elif triplet.sum() >= 4 and triplet.sum() / (triplet.sum() + straight.sum()) >= REPEAT_FAMILY[1]:
            fam = TRIPLET
        else:
            return None
    families[start] = fam
    t0 = b * TICKS
    p = (t0 + np.arange(VOCAB.swing0 - VOCAB.time0)) % TICKS
    other = (p % (TICKS // 16) != 0) if fam == STRAIGHT else (p % (TICKS // 16) == 0) & (p % (TICKS // 2) != 0)
    other &= np.arange(len(p)) >= start * TICKS - t0
    bias = torch.from_numpy(-amount * w * other.astype(np.float32)).to(dev)

    def hook(lg, rules):
        for i, r in enumerate(rules):
            if r.need_note is not None or r.need_dur:
                continue
            lo = 0 if r.tick is None else r.tick + 1 - r.t0
            hi = r.end - r.t0
            if lo >= hi or not bias[lo:hi].any():
                continue
            seg = lg[i, VOCAB.time0 + lo:VOCAB.time0 + hi]
            moved = seg + bias[lo:hi]
            lg[i, VOCAB.time0 + lo:VOCAB.time0 + hi] = moved - torch.logsumexp(moved, 0) + torch.logsumexp(seg, 0)
    return hook


MAP_SAMPLE_STARS, MAP_TEMP, MAP_TOP_P = [7, 11], [0.9, 1.0], [0.95, 0.98]


DOT_TEMP = 0.2


DOT_BOOST_STARS, DOT_BOOST = 10.0, None
DOT_LOW_STARS, DOT_LOW = [8.0, 9.5], [1.0, 0.7]


def dot_bias(temp, stars=None, boost=0.0, low=None):
    b = DOT_TEMP * max(temp - 0.9, 0.0) / 0.1
    boost = boost if DOT_BOOST is None else DOT_BOOST
    if stars is None:
        return b
    if stars < DOT_BOOST_STARS:
        xs, ys = low if low else (DOT_LOW_STARS, DOT_LOW)
        boost = float(np.interp(stars, list(xs) + [DOT_BOOST_STARS], list(ys) + [boost])) if DOT_LOW is not None else 0.0
    return b - boost


def map_sampling(stars):
    s = MAP_SAMPLE_STARS[0] if stars is None else stars
    return float(np.interp(s, MAP_SAMPLE_STARS, MAP_TEMP)), float(np.interp(s, MAP_SAMPLE_STARS, MAP_TOP_P))


def pick_candidate(counts, spread=1.25):
    med = np.median(counts)
    for i, c in enumerate(counts):
        if med / spread <= c <= med * spread or abs(c - med) <= 2:
            return i
    return int(np.argmin(np.abs(counts - med)))

RESET_BEATS, RESET_ALONE, RESET_MIN_S = 1.0, 4.0, FLOOR_MIN_S
RESET_SWEEP, RESET_STEP_S = 0.45, 0.04
RESET_SAME_SWING_S = 0.07
RESET_OTHER_S = 0.2
RESET_LEAD_S = 0.1
RESET_CUE = 4


def _hand_resets(notes, secs, h):
    out, face, last = [], None, None
    for i in np.where(notes["color"] == h)[0]:
        d = int(notes["cut_dir"][i])
        if last is not None and secs[i] - secs[last] < RESET_SAME_SWING_S:
            last = i
            continue
        f = None if d >= 8 else d in FOREHAND_DIRS[h]
        if last is not None and f is not None and f == face and int(notes["cut_dir"][last]) < 8:
            out.append((last, i))
        face = f if f is not None else (None if face is None else not face)
        last = i
    return out


def reset_bombs(notes, bombs, walls, to_seconds, seed=0, cell_gap_beats=CELL_GAP_BEATS):
    from .beatmap import BOMB_DTYPE
    notes = np.sort(notes, order="beat")
    secs = to_seconds(notes["beat"])
    rng = np.random.default_rng(seed)
    pairs = [(h, p, n) for h in (0, 1) for p, n in _hand_resets(notes, secs, h)]
    beats = notes["beat"]
    rows = []
    drop = np.zeros(len(bombs), bool)
    side = []
    for h, p, n in pairs:
        at = (bombs["beat"] > beats[p]) & (bombs["beat"] < beats[n])
        if np.any(at) and not _in_path(notes, p, n, bombs[at]):
            side.append((h, p, n))
        if int(notes["cut_dir"][p]) not in DOWN_DIRS or secs[n] - secs[p] < RESET_MIN_S:
            continue
        b0, b1 = float(beats[p]), float(beats[n])
        gap = b1 - b0
        both = any(o != h and min(float(beats[y]), b1) - max(float(beats[x]), b0) >= 0.5 * gap for o, x, y in pairs)
        gap_bombs = (bombs["beat"] > b0) & (bombs["beat"] < b1)
        small = 0 < np.sum(gap_bombs & ~drop) < RESET_CUE
        if gap < RESET_BEATS or not both and gap < RESET_ALONE and not small:
            continue
        if any(b0 < r[1] and r[0] < b1 for r in rows):
            continue
        if np.any(gap_bombs & ~drop) and _in_path(notes, p, n, bombs[gap_bombs & ~drop]) and not small:
            continue
        spb = float(secs[n] - secs[p]) / gap
        beat = max(b0 + gap * 2 / 3, b1 - FLOOR_FAR_S / spb)
        up = secs[(secs > secs[p]) & np.isin(notes["cut_dir"], list(UP_DIRS))]
        if len(up) and up[0] - UP_CLEAR_S - 0.01 < float(secs[p]) + (beat - b0) * spb:
            beat = b0 + (float(up[0]) - UP_CLEAR_S - 0.01 - float(secs[p])) / spb
            if beat < b0 + RESET_LEAD_S / spb:
                continue
        beat = int(beat * TICKS / 4) * 4 / TICKS if beat < b0 + gap * 2 / 3 else round(beat * TICKS / 4) * 4 / TICKS
        t = float(to_seconds(np.array([beat]))[0])
        cols = [c for c in range(4) if _bomb_fits(notes, secs, walls, beat, t, c, 0, None if both else h, cell_gap_beats)]
        walled = sum(_walled(walls, beat, c, cell_gap_beats) for c in range(4))
        lanes = {int(notes["line"][p]), int(notes["line"][n])}
        if len(cols) >= 2 and len(cols) + walled >= 3 and lanes & set(cols):
            rows.append((b0, b1, beat, None if both else h, cols))
            drop |= gap_bombs
    bombs = _into_path(bombs, drop, notes, secs, walls, to_seconds, side, cell_gap_beats)
    new = [(beat, c, 0) for _, _, beat, _, cols in rows for c in cols]
    add = np.zeros(len(new), BOMB_DTYPE)
    if new:
        add["beat"], add["line"], add["layer"] = zip(*new)
    out = np.concatenate([bombs, add])
    out = out[np.argsort(out["beat"], kind="stable")]
    out = _sweep(out, notes, secs, walls, to_seconds, pairs, rng, cell_gap_beats)
    out["time"] = to_seconds(out["beat"])
    out = _unblock_up(out, notes, secs)
    return out[np.argsort(out["beat"], kind="stable")]


UP_CLEAR_S = 0.35


def _unblock_up(bombs, notes, secs=None):
    secs = notes["time"] if secs is None else secs
    near = np.zeros(len(bombs), bool)
    for h in (0, 1):
        up = (notes["color"] == h) & np.isin(notes["cut_dir"], list(UP_DIRS))
        for t, x in zip(secs[up], notes["line"][up]):
            near |= (bombs["layer"] == 0) & (bombs["time"] > t - UP_CLEAR_S) & (bombs["time"] < t) & (np.abs(bombs["line"] - x) <= 1)
    tick0 = np.round(bombs["beat"] * TICKS).astype(np.int64)
    for k in np.unique(tick0[near]):
        at = (tick0 == k) & (bombs["layer"] == 0)
        if at.sum() >= 3 and 0 < (at & ~near).sum() < RESET_CUE:
            near |= at
    bombs = bombs[~near]
    floor, tick = bombs["layer"] == 0, np.round(bombs["beat"] * TICKS).astype(np.int64)
    ticks, counts = np.unique(tick[floor], return_counts=True)
    rows = ticks[counts >= 3]
    if not len(rows):
        return bombs
    bad = np.zeros(len(rows), bool)
    for h in (0, 1):
        m = notes[notes["color"] == h]
        if len(m) < 2:
            continue
        b, d = np.round(m["beat"] * TICKS).astype(np.int64), m["cut_dir"]
        for i in np.flatnonzero(np.isin(d[:-1], list(DOWN_DIRS)) & np.isin(d[1:], list(UP_DIRS)) & (b[1:] > b[:-1])):
            bad |= (rows > b[i]) & (rows < b[i + 1])
    if not bad.any():
        return bombs
    return bombs[~(floor & np.isin(tick, rows[bad]))]


def _into_path(bombs, drop, notes, secs, walls, to_seconds, side, cell_gap_beats):
    bombs, keep = bombs.copy(), ~drop
    for h, p, n in side:
        at = np.flatnonzero((bombs["beat"] > notes["beat"][p]) & (bombs["beat"] < notes["beat"][n]) & keep)
        if not len(at) or _in_path(notes, p, n, bombs[at]):
            continue
        lanes = np.array(sorted({int(notes["line"][p]), int(notes["line"][n])}))
        to = lanes[np.abs(bombs["line"][at][:, None] - lanes[None]).argmin(1)]
        times = to_seconds(bombs["beat"][at])
        fits = all(_bomb_fits(notes, secs, walls, float(bombs["beat"][j]), float(t), int(c), int(bombs["layer"][j]), h,
                              cell_gap_beats) for j, t, c in zip(at, times, to))
        fits = fits and float(secs[n] - np.min(times)) >= RESET_LEAD_S
        cells = {(float(bombs["beat"][j]), int(c), int(bombs["layer"][j])) for j, c in zip(at, to)}
        fits = fits and not any(all((b, c, r) in cells for r in range(3)) for b, c, _ in cells)
        moved = bombs[at].copy()
        moved["line"] = to
        fits = fits and all(_in_path(notes, p, n, moved[k:k + 1]) for k in range(len(moved)))
        if fits:
            bombs["line"][at] = to
            seen = set()
            for j in at:
                key = (float(bombs["beat"][j]), int(bombs["line"][j]), int(bombs["layer"][j]))
                keep[j] = key not in seen
                seen.add(key)
        else:
            keep[at] = False
    return bombs[keep]


def _in_path(notes, p, n, bombs):
    d, row = int(notes["cut_dir"][p]), int(notes["layer"][p])
    side = bombs["layer"] <= row if d in DOWN_DIRS else bombs["layer"] >= row if d in UP_DIRS else True
    return bool(np.any(side & np.isin(bombs["line"], [int(notes["line"][p]), int(notes["line"][n])])))


def _sweep(bombs, notes, secs, walls, to_seconds, pairs, rng, cell_gap_beats):
    bombs, beats, seen = bombs.copy(), notes["beat"], set()
    for h, p, n in pairs:
        b0, b1 = float(beats[p]), float(beats[n])
        at = np.where((bombs["beat"] > b0) & (bombs["beat"] < b1))[0]
        moments = np.unique(bombs["beat"][at])
        if len(moments) != 1 or float(moments[0]) in seen or np.any(bombs["layer"][at] != 0) or len(at) < 3:
            continue
        seen.add(float(moments[0]))
        if rng.random() >= RESET_SWEEP:
            continue
        step = RESET_STEP_S * (b1 - b0) / float(secs[n] - secs[p])
        order = at[np.argsort(bombs["line"][at])]
        order = order[::-1] if rng.random() < 0.5 else order
        start = float(moments[0]) - step * (len(order) - 1) / 2
        spots = [start + i * step for i in range(len(order))]
        if spots[0] <= b0 or spots[-1] >= b1:
            continue
        times = to_seconds(np.array(spots))
        if all(_bomb_fits(notes, secs, walls, s, float(t), int(bombs["line"][j]), 0, None, cell_gap_beats)
               for s, t, j in zip(spots, times, order)):
            bombs["beat"][order] = spots
    return bombs


def _bomb_fits(notes, secs, walls, beat, t, col, row, h, cell_gap_beats):
    in_col = notes["line"] == col
    if np.any(in_col & (notes["layer"] == row) & (np.abs(notes["beat"] - beat) < cell_gap_beats)):
        return False
    if h is not None and np.any(in_col & (notes["color"] == 1 - h) & (np.abs(secs - t) < RESET_OTHER_S)):
        return False
    return not _walled(walls, beat, col, cell_gap_beats)


def _walled(walls, beat, col, cell_gap_beats):
    return any(w["beat"] - cell_gap_beats <= beat <= w["beat"] + w["duration"] + cell_gap_beats
               and w["line"] <= col < w["line"] + w["width"] for w in walls)
