"""
nba_rm_strategy.py
===============================================================================
Reverse-momentum (fade-the-burst) strategy for Kalshi NBA game-winner markets.

Everything is quoted in HOME-team YES probability.  The strategy watches the
mid; when it moves by at least `thresh` within `window_s` seconds (a "burst",
typically a scoring run), it takes the other side:

    burst up   (home win prob jumped)   -> sell home / buy away
    burst down (home win prob dropped)  -> buy home

`direction=+1` flips the sign (follow the burst) and is kept only as the
momentum control in the backtest.

Entry      taker  IOC at the touch, limit touch +/- max_slip
           maker  post-only limit `maker_offset` through the mid, alive
                  `maker_ttl_s`; cancelled if not filled
Exit       time    taker after `hold_s`
           tpsl    resting maker take-profit at entry +/- tp, taker stop at
                   -sl (on the mid), taker after `hold_s`
           settle  hold to the final whistle
One position per game; a new signal needs `cooldown_s` since the last exit.

`ReverseMomentum` is the event-driven implementation the live trader runs.
nba_rm_backtest.py has a vectorised twin of the same rules (and a replay test
that checks the two agree on recorded games).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, asdict, replace
from typing import Deque, List, Optional, Tuple

TIP_LAG_S = 11 * 60          # actual tip ~ 11 min after Kalshi's scheduled start
VOL_LOOKBACK_S = 20 * 60     # trailing window for the vol-normalised threshold
VOL_LAG_S = 60               # sigma = std of 60 s mid changes over that window


# ═══════════════════════════════════════════════════════════════════════════
# FEES (KXNBAGAME: fee_type quadratic_with_maker_fees)
# ═══════════════════════════════════════════════════════════════════════════

def taker_fee(contracts: float, p: float) -> float:
    """$ per fill: 0.07 * C * P * (1-P), rounded UP at the 6th decimal
    (verified on live NBA fills Nov 2026; not to the cent per order)."""
    return math.ceil(round(0.07 * contracts * p * (1 - p) * 1e6, 3)) / 1e6


def maker_fee(contracts: float, p: float) -> float:
    return math.ceil(round(0.0175 * contracts * p * (1 - p) * 1e6, 3)) / 1e6


# ═══════════════════════════════════════════════════════════════════════════
# PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Params:
    window_s: float = 60.0
    thresh: float = 0.05          # prob units, or a multiple of sigma when vol_norm
    vol_norm: bool = False
    entry: str = "taker"          # taker | maker
    maker_offset: float = 0.01
    maker_ttl_s: float = 30.0
    exit: str = "time"            # time | tpsl | settle
    hold_s: float = 300.0
    tp: float = 0.03
    sl: float = 0.03
    min_minute: float = 2.0       # game minutes since the (estimated) tip
    max_minute: float = 999.0
    p_lo: float = 0.10            # only trade while the mid is inside [p_lo, p_hi]
    p_hi: float = 0.90
    cooldown_s: float = 60.0
    max_slip: float = 0.02
    latency_s: float = 1.0
    contracts: int = 100
    direction: int = -1           # -1 fade (reverse momentum), +1 follow

    def label(self) -> str:
        th = f"{self.thresh:g}sd" if self.vol_norm else f"{self.thresh * 100:g}c"
        en = "T" if self.entry == "taker" else f"M{self.maker_offset * 100:g}"
        ex = {"time": f"t{self.hold_s:g}", "settle": "settle",
              "tpsl": f"tp{self.tp * 100:g}/sl{self.sl * 100:g}/t{self.hold_s:g}"}[self.exit]
        ph = "" if self.max_minute >= 999 else f" m<{self.max_minute:g}"
        if self.min_minute != 2.0:
            ph += f" m>={self.min_minute:g}"
        d = "" if self.direction == -1 else " FOLLOW"
        return f"W{self.window_s:g} {th} {en} {ex}{ph}{d}"

    def asdict(self) -> dict:
        return asdict(self)


# The canonical spec: fade a 5c move within 60 s, taker in, taker out after 5 min.
DEFAULT = Params()

# Highest game-clustered t among training-grid configs with >= 200 trades
# (nba_rm_report.py).  Train +4.9c/contract (t 2.2), test +1.3c (t 0.55):
# not distinguishable from zero.  See nba_rm_paper/.
SELECTED = Params(window_s=180, thresh=4.0, vol_norm=True, entry="maker", maker_offset=0.02,
                  exit="settle", max_minute=105.0)

# SELECTED with no entries before game minute 5.  Right after tip sigma is still
# estimated mostly from the quiet pre-game book, so early moves clear 4 sigma
# easily; those opening trades lost in test (-1.9c).  Train +3.7c (t 1.38),
# test +2.5c (t 0.91) -- but the variant was chosen AFTER looking at the test
# set, so only games played from 2026-11-03 on are a clean test of it.
SELECTED_M5 = replace(SELECTED, min_minute=5.0)

CONFIGS = {"canonical": DEFAULT, "selected": SELECTED, "selected5": SELECTED_M5}


# ═══════════════════════════════════════════════════════════════════════════
# EVENT-DRIVEN STRATEGY
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Intent:
    """An order the strategy wants.  side +1 buys home YES, -1 sells it
    (equivalently buys the away team).  price is the limit in prob units."""
    side: int
    qty: float
    price: float
    tif: str                      # "ioc" | "gtc"
    tag: str                      # entry | tp | sl | time
    ttl_s: Optional[float] = None


@dataclass
class Position:
    side: int = 0
    qty: float = 0.0
    entry_px: float = float("nan")
    entry_t: float = 0.0


class ReverseMomentum:
    """
    One instance per game.  Feed it quotes (`on_quote`) and its own fills
    (`on_fill`); it returns Intents and never talks to the exchange itself.
    Times are unix seconds.
    """

    def __init__(self, p: Params, tip_s: float) -> None:
        self.p = p
        self.tip_s = tip_s                       # estimated actual tip-off
        self.hist: Deque[Tuple[float, float]] = deque()   # (t, mid) for the burst window
        self.ref: Optional[float] = None         # mid at or before t - window
        self.grid: Deque[Tuple[float, float]] = deque()   # 1 s mid samples for sigma
        self.pos = Position()
        self.working: Optional[Intent] = None    # resting entry or take-profit order
        self.working_t = 0.0
        self.pending_ioc = False
        self.last_exit = -1e18
        self.last_signal = -1e18
        self.mid: Optional[float] = None
        self.trades: List[dict] = []

    # -- features -----------------------------------------------------------
    def _update(self, t: float, mid: float) -> None:
        self.mid = mid
        self.hist.append((t, mid))
        cut = t - self.p.window_s
        while len(self.hist) > 1 and self.hist[1][0] <= cut:
            self.hist.popleft()
        self.ref = self.hist[0][1] if self.hist[0][0] <= cut else None
        if self.p.vol_norm:
            sec = math.floor(t)
            if not self.grid or self.grid[-1][0] < sec:
                last = self.grid[-1] if self.grid else None
                if last is not None:                # carry the mid across quiet seconds
                    for s in range(int(last[0]) + 1, sec):
                        self.grid.append((s, last[1]))
                self.grid.append((sec, mid))
            else:
                self.grid[-1] = (sec, mid)
            while self.grid and self.grid[0][0] < sec - VOL_LOOKBACK_S - VOL_LAG_S:
                self.grid.popleft()

    def sigma(self) -> Optional[float]:
        """Std of 60 s mid changes over the trailing 20 min (None while warming up)."""
        g = self.grid
        if len(g) < VOL_LOOKBACK_S // 2 + VOL_LAG_S:
            return None
        v = [g[i][1] - g[i - VOL_LAG_S][1] for i in range(VOL_LAG_S, len(g) - 1)]
        n = len(v)
        m = sum(v) / n
        return math.sqrt(max(sum((x - m) ** 2 for x in v) / (n - 1), 0.0))

    def move(self) -> Optional[float]:
        return None if self.ref is None or self.mid is None else self.mid - self.ref

    def minute(self, t: float) -> float:
        return (t - self.tip_s) / 60.0

    # -- decisions ----------------------------------------------------------
    def on_quote(self, t: float, bid: float, ask: float) -> List[Intent]:
        if not (0 < bid < ask < 1):
            return []
        mid = 0.5 * (bid + ask)
        self._update(t, mid)
        p = self.p
        out: List[Intent] = []

        # resting entry expired?
        if self.working is not None and self.working.tag == "entry" and \
                t - self.working_t >= p.maker_ttl_s:
            self.working = None
            out.append(Intent(0, 0, 0, "cancel", "entry"))

        if self.pos.side != 0:
            if self.pending_ioc:
                return out
            s = self.pos.side
            if p.exit == "settle":
                return out
            pnl_mid = s * (mid - self.pos.entry_px)
            reason = None
            if p.exit == "tpsl" and pnl_mid <= -p.sl + 1e-9:
                reason = "sl"
            elif t - self.pos.entry_t >= p.hold_s:
                reason = "time"
            if reason:
                if self.working is not None:
                    out.append(Intent(0, 0, 0, "cancel", "tp"))
                    self.working = None
                lim = bid - p.max_slip if s > 0 else ask + p.max_slip
                out.append(Intent(-s, self.pos.qty, lim, "ioc", reason))
                self.pending_ioc = True
            return out

        if self.working is not None or self.pending_ioc:
            return out
        mv = self.move()
        if mv is None:
            return out
        thr = p.thresh
        if p.vol_norm:
            sd = self.sigma()
            if sd is None or sd <= 0:
                return out
            thr = p.thresh * sd * math.sqrt(p.window_s / VOL_LAG_S)
        m = self.minute(t)
        if abs(mv) < thr - 1e-9 or not (p.min_minute <= m < p.max_minute) or \
                not (p.p_lo <= mid <= p.p_hi):
            return out
        if t - self.last_exit < p.cooldown_s or t - self.last_signal < p.cooldown_s:
            return out
        side = int(p.direction * (1 if mv > 0 else -1))
        self.last_signal = t
        if p.entry == "taker":
            lim = ask + p.max_slip if side > 0 else bid - p.max_slip
            out.append(Intent(side, p.contracts, lim, "ioc", "entry"))
            self.pending_ioc = True
        else:
            lim = round(mid - side * p.maker_offset, 2)
            self.working = Intent(side, p.contracts, lim, "gtc", "entry", p.maker_ttl_s)
            self.working_t = t
            out.append(self.working)
        return out

    def on_fill(self, t: float, it: Intent, px: float, qty: float, fee: float) -> List[Intent]:
        """Report a fill of one of this strategy's Intents."""
        out: List[Intent] = []
        p = self.p
        if it.tag == "entry":
            self.pending_ioc = False
            self.working = None
            if qty <= 0:
                return out
            self.pos = Position(it.side, qty, px, t)
            self.trades.append({"entry_t": t, "side": it.side, "qty": qty, "entry_px": px,
                                "entry_fee": fee, "entry_kind": it.tif})
            if p.exit == "tpsl":
                tp = round(px + it.side * p.tp, 2)
                if 0 < tp < 1:
                    self.working = Intent(-it.side, qty, tp, "gtc", "tp")
                    self.working_t = t
                    out.append(self.working)
        else:
            self.pending_ioc = False
            if it.tag == "tp":
                self.working = None
            if qty <= 0:
                return out
            tr = self.trades[-1]
            tr.update({"exit_t": t, "exit_px": px, "exit_fee": fee, "exit_reason": it.tag})
            self.pos = Position()
            self.last_exit = t
        return out

    def on_unfilled(self, it: Intent) -> None:
        """An IOC came back empty (or a resting order was cancelled)."""
        self.pending_ioc = False
        if it.tag == "entry":
            self.working = None

    def settle(self, y: int) -> None:
        if self.pos.side != 0 and self.trades:
            self.trades[-1].update({"exit_t": None, "exit_px": float(y), "exit_fee": 0.0,
                                    "exit_reason": "settle"})
            self.pos = Position()
