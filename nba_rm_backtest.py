"""
nba_rm_backtest.py
===============================================================================
Backtest of the NBA reverse-momentum strategy (nba_rm_strategy.py) on the
Kalshi KXNBAGAME trade tape (nba_rm_data.py).

Market model (per game, HOME-YES terms, both books merged)
------------------------------------------------------------------------------
    ask proxy   last aggressive-BUY print      (someone lifted the offer)
    bid proxy   last aggressive-SELL print
    mid         their average; a quote is valid while bid < ask
    taker buy   fills at the first aggressive-buy print >= latency after the
                decision (that print's price is the ask at that moment); an
                entry IOC whose fill would be worse than touch + max_slip misses
    taker sell  first aggressive-sell print, symmetric
    maker       a resting limit fills only when a later print trades strictly
                THROUGH it (queue position is never assumed)
    fees        taker ceil(0.07 C P(1-P)), maker ceil(0.0175 C P(1-P)) per order
    settlement  open positions pay 1/0 at the final whistle

The simulator is vectorised per game (searchsorted over the tape) so a grid of
~1,000 configurations runs in minutes.  `replay` drives the event-driven
ReverseMomentum class through a tick-by-tick simulated exchange with the same
fill rules and checks both produce the same trades.

Split
------------------------------------------------------------------------------
    train  games tipping before 2026-02-01  (2024-25 playoffs, 2025-26 Oct-Jan)
    test   2026-02-01 onward                (2025-26 Feb-Jun incl. playoffs,
                                             2026-27 regular season to date)
Preseason games are excluded.

USAGE
------------------------------------------------------------------------------
    python nba_rm_backtest.py prep            # per-game arrays from the tape
    python nba_rm_backtest.py replay [n]      # event-driven vs vectorised check
    python nba_rm_backtest.py search train    # 3,360-point lattice on TRAIN only
    python nba_rm_backtest.py search test     # same lattice on the held-out games
    python nba_rm_backtest.py search train grid   # the original hand-picked 1,080 grid
    python nba_rm_backtest.py evaluate        # chosen configs on train + test
"""

from __future__ import annotations

import itertools
import math
import os
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nba_rm_data import CACHE_DIR, TAPE_PKL, GAMES_PKL
from nba_rm_strategy import (Params, ReverseMomentum, Intent, taker_fee, maker_fee,
                             TIP_LAG_S, VOL_LOOKBACK_S, VOL_LAG_S)

ARR_PKL = os.path.join(CACHE_DIR, "game_arrays.pkl")
OUT_DIR = os.path.join(CACHE_DIR, "bt")
SPLIT = pd.Timestamp("2026-02-01")
WORKERS = 2                   # each worker needs ~2 GB of memory


# ═══════════════════════════════════════════════════════════════════════════
# PREP
# ═══════════════════════════════════════════════════════════════════════════

def game_arrays(t_ms: np.ndarray, px: np.ndarray, up: np.ndarray) -> dict:
    t = t_ms.astype(np.float64) / 1000.0
    px = px.astype(np.float64)
    ask = pd.Series(np.where(up, px, np.nan)).ffill().values
    bid = pd.Series(np.where(~up, px, np.nan)).ffill().values
    valid = (bid > 0) & (ask < 1) & (bid < ask)
    mid = 0.5 * (bid + ask)
    # sigma of 60 s mid changes over the trailing 20 min, on a 1 s grid of the
    # last valid mid in each second (same construction as ReverseMomentum.sigma)
    sig = np.full(len(t), np.nan)
    vi = np.flatnonzero(valid)
    if len(vi):
        sec = np.floor(t[vi]).astype(np.int64)
        s0, s1 = sec[0], sec[-1]
        g = pd.Series(mid[vi]).groupby(sec).last()
        g = g.reindex(np.arange(s0, s1 + 1)).ffill()
        d = g.diff(VOL_LAG_S)
        sd = d.rolling(VOL_LOOKBACK_S, min_periods=VOL_LOOKBACK_S // 2).std()
        # at a print in second s the strategy has seen diffs up to s-1
        sd_prev = sd.shift(1)
        sig[vi] = sd_prev.reindex(sec).values
    return {"t": t, "px": px, "up": up.astype(bool), "bid": bid, "ask": ask,
            "mid": mid, "valid": valid, "sig": sig}


def prep() -> None:
    T = pd.read_pickle(TAPE_PKL)
    G = pd.read_pickle(GAMES_PKL)
    G = G[~G["preseason"]].set_index("game")
    T = T[T["game"].isin(G.index)]
    out = {}
    for g, d in T.groupby("game", observed=True):
        a = game_arrays(d["t_ms"].values, d["px"].values, d["taker_up"].values)
        a["tip"] = G.loc[g, "tip"].timestamp() + TIP_LAG_S
        a["y"] = int(G.loc[g, "y"])
        a["train"] = bool(G.loc[g, "tip"] < SPLIT)
        out[g] = a
    with open(ARR_PKL, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    n = sum(len(a["t"]) for a in out.values())
    print(f"  {len(out)} games, {n:,} prints  "
          f"(train {sum(a['train'] for a in out.values())}, test {sum(not a['train'] for a in out.values())})")


def load_arrays() -> Dict[str, dict]:
    with open(ARR_PKL, "rb") as f:
        return pickle.load(f)


# ═══════════════════════════════════════════════════════════════════════════
# VECTORISED SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════

def _next_print(a: dict, k0: int, aggressive_up: bool) -> int:
    """First index >= k0 with taker side == aggressive_up (len(t) if none)."""
    up = a["up"]
    idx = a["_upi"] if aggressive_up else a["_dni"]
    j = np.searchsorted(idx, k0)
    return int(idx[j]) if j < len(idx) else len(a["t"])


def _index(a: dict) -> None:
    if "_upi" not in a:
        a["_upi"] = np.flatnonzero(a["up"])
        a["_dni"] = np.flatnonzero(~a["up"])
        a["_vi"] = np.flatnonzero(a["valid"])


def candidates(a: dict, p: Params) -> np.ndarray:
    """Indices of valid quotes where the burst rule fires (before position /
    cooldown logic), in time order."""
    _index(a)
    vi = a["_vi"]
    if len(vi) == 0:
        return vi
    t, mid = a["t"][vi], a["mid"][vi]
    j = np.searchsorted(t, t - p.window_s, side="right") - 1
    mv = np.where(j >= 0, mid - mid[np.clip(j, 0, None)], np.nan)
    if p.vol_norm:
        thr = p.thresh * a["sig"][vi] * math.sqrt(p.window_s / VOL_LAG_S)
        ok = np.abs(mv) >= thr
        ok &= a["sig"][vi] > 0
    else:
        ok = np.abs(mv) >= p.thresh - 1e-9
    m = (t - a["tip"]) / 60.0
    ok &= (m >= p.min_minute) & (m < p.max_minute) & (mid >= p.p_lo) & (mid <= p.p_hi)
    a["_mv"] = (vi, mv)
    return vi[ok & ~np.isnan(mv)]


def simulate(a: dict, p: Params, cand: Optional[np.ndarray] = None,
             fees: bool = True) -> List[dict]:
    """Trades for one game under `p`.  Mirrors ReverseMomentum + replay exchange."""
    _index(a)
    if cand is None:
        cand = candidates(a, p)
    t, px, bid, ask, mid = a["t"], a["px"], a["bid"], a["ask"], a["mid"]
    vi = a["_vi"]
    N = len(t)
    trades = []
    free_t = -1e18
    ci = 0
    while ci < len(cand):
        i = int(cand[ci])
        if t[i] < free_t:
            ci = int(np.searchsorted(t[cand], free_t, side="left"))
            continue
        # move sign at i
        vpos = np.searchsorted(vi, i)
        mv = a["_mv"][1][vpos]
        s = int(p.direction * (1 if mv > 0 else -1))
        t_sig = t[i]
        last_signal = t_sig
        # ---- entry --------------------------------------------------------
        if p.entry == "taker":
            k = _next_print(a, int(np.searchsorted(t, t_sig + p.latency_s, side="left")), s > 0)
            lim = ask[i] + p.max_slip if s > 0 else bid[i] - p.max_slip
            if k >= N or (s > 0 and px[k] > lim + 1e-9) or (s < 0 and px[k] < lim - 1e-9):
                # IOC missed; strategy re-arms after it learns (at the fill-check print)
                free_t = max(last_signal + p.cooldown_s, t[min(k, N - 1)])
                ci += 1
                continue
            e_px, e_t, e_fee = px[k], t[k], (taker_fee(p.contracts, px[k]) if fees else 0.0)
            e_k = k
            e_kind = "ioc"
        else:
            lim = round(mid[i] - s * p.maker_offset, 2)
            k0 = int(np.searchsorted(t, t_sig + p.latency_s, side="left"))
            k1 = int(np.searchsorted(t, t_sig + p.maker_ttl_s, side="left"))
            seg = px[k0:k1]
            f = np.flatnonzero(seg < lim - 1e-9) if s > 0 else np.flatnonzero(seg > lim + 1e-9)
            if len(f) == 0:
                # cancelled at the first valid quote >= ttl, re-arm after cooldown
                free_t = max(last_signal + p.cooldown_s, t_sig + p.maker_ttl_s)
                ci += 1
                continue
            e_k = k0 + int(f[0])
            e_px, e_t = lim, t[e_k]
            e_fee = maker_fee(p.contracts, lim) if fees else 0.0
            e_kind = "gtc"
        tr = {"t_sig": t_sig, "side": s, "qty": p.contracts, "entry_px": e_px, "entry_t": e_t,
              "entry_fee": e_fee, "entry_kind": e_kind, "mid0": mid[i], "move": mv,
              "minute": (t_sig - a["tip"]) / 60.0}
        # ---- exit ---------------------------------------------------------
        x = None
        if p.exit != "settle":
            # first valid quote at/after the entry fill where time / stop triggers
            v0 = np.searchsorted(vi, e_k)
            vt = vi[v0:]
            trig = None
            reason = None
            kt = np.searchsorted(t[vt], e_t + p.hold_s, side="left")
            ks = len(vt)
            if p.exit == "tpsl":
                pn = s * (mid[vt] - e_px)
                hit = np.flatnonzero(pn <= -p.sl + 1e-9)
                ks = int(hit[0]) if len(hit) else len(vt)
            if min(kt, ks) < len(vt):
                q = min(kt, ks)
                trig = int(vt[q])
                reason = "sl" if ks <= kt else "time"
            # resting take-profit, live after latency, strict trade-through
            tp_k = None
            if p.exit == "tpsl":
                tp = round(e_px + s * p.tp, 2)
                if 0 < tp < 1:
                    k0 = int(np.searchsorted(t, e_t + p.latency_s, side="left"))
                    k1 = trig + 1 if trig is not None else N
                    seg = px[k0:k1]
                    f = np.flatnonzero(seg > tp + 1e-9) if s > 0 else np.flatnonzero(seg < tp - 1e-9)
                    if len(f):
                        tp_k = k0 + int(f[0])
            if tp_k is not None and (trig is None or tp_k <= trig):
                x = (tp, t[tp_k], maker_fee(p.contracts, tp) if fees else 0.0, "tp")
            elif trig is not None:
                k = _next_print(a, int(np.searchsorted(t, t[trig] + p.latency_s, side="left")), s < 0)
                if k < N:
                    x = (px[k], t[k], taker_fee(p.contracts, px[k]) if fees else 0.0, reason)
        if x is None:
            x = (float(a["y"]), t[-1], 0.0, "settle")
        tr.update({"exit_px": x[0], "exit_t": x[1], "exit_fee": x[2], "exit_reason": x[3]})
        trades.append(tr)
        if x[3] == "settle":
            break
        free_t = max(x[1] + p.cooldown_s, last_signal + p.cooldown_s)
        ci += 1
    for tr in trades:
        tr["gross"] = tr["qty"] * tr["side"] * (tr["exit_px"] - tr["entry_px"])
        tr["fees"] = tr["entry_fee"] + tr["exit_fee"]
        tr["pnl"] = tr["gross"] - tr["fees"]
    return trades


def run(arrs: Dict[str, dict], p: Params, games: Optional[List[str]] = None,
        fees: bool = True) -> pd.DataFrame:
    rows = []
    for g in games if games is not None else arrs:
        a = arrs[g]
        for tr in simulate(a, p, fees=fees):
            tr["game"] = g
            tr["train"] = a["train"]
            rows.append(tr)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════

def summarize(tr: pd.DataFrame, n_games: int) -> dict:
    if len(tr) == 0:
        return {"trades": 0, "games_traded": 0, "net_c": np.nan, "gross_c": np.nan,
                "fee_c": np.nan, "pnl": 0.0, "t_game": np.nan, "win": np.nan}
    q = tr["qty"].sum()
    pg = tr.groupby("game")["pnl"].sum()
    # games with no trades contribute zero
    vals = np.concatenate([pg.values, np.zeros(max(n_games - len(pg), 0))])
    t_game = vals.mean() / (vals.std(ddof=1) / math.sqrt(len(vals))) if vals.std() > 0 else np.nan
    return {"trades": len(tr), "games_traded": tr["game"].nunique(),
            "net_c": 100 * tr["pnl"].sum() / q, "gross_c": 100 * tr["gross"].sum() / q,
            "fee_c": 100 * tr["fees"].sum() / q, "pnl": tr["pnl"].sum(),
            "t_game": t_game, "win": (tr["pnl"] > 0).mean()}


# ═══════════════════════════════════════════════════════════════════════════
# GRID SEARCH (TRAIN ONLY)
# ═══════════════════════════════════════════════════════════════════════════

def grid() -> List[Params]:
    out = []
    sig = [(w, th, False) for w in (10, 30, 60, 180, 600) for th in (0.03, 0.05, 0.08, 0.12)]
    sig += [(w, th, True) for w in (10, 30, 60, 180, 600) for th in (3.0, 4.0)]
    entries = [("taker", 0.0), ("maker", 0.01), ("maker", 0.02)]
    exits = [("time", 60, 0, 0), ("time", 300, 0, 0), ("time", 900, 0, 0),
             ("tpsl", 900, 0.03, 0.03), ("tpsl", 900, 0.05, 0.05), ("settle", 0, 0, 0)]
    phases = [999.0, 105.0]
    for (w, th, vn), (en, off), (ex, h, tp, sl), mx in itertools.product(sig, entries, exits, phases):
        out.append(Params(window_s=w, thresh=th, vol_norm=vn, entry=en, maker_offset=off or 0.01,
                          exit=ex, hold_s=h or 300.0, tp=tp or 0.03, sl=sl or 0.03,
                          max_minute=mx))
    return out


# Evenly spaced lattice over every parameter, replacing the hand-picked grid:
# windows double from 10 s to 640 s, thresholds step 2c (or 1 sigma), maker
# offsets step 1c, holds double from 1 to 16 min, plus hold-to-settle.
LATTICE = {
    "window_s": [10, 20, 40, 80, 160, 320, 640],
    "thresh_c": [0.02, 0.04, 0.06, 0.08, 0.10, 0.12],
    "thresh_sd": [2.0, 3.0, 4.0, 5.0],
    "maker_offset": [0.0, 0.01, 0.02, 0.03],          # 0 = taker entry
    "hold_s": [60, 120, 240, 480, 960, None],         # None = hold to settlement
    "max_minute": [999.0, 105.0],
}


def lattice() -> List[Params]:
    L = LATTICE
    th = [(t, False) for t in L["thresh_c"]] + [(t, True) for t in L["thresh_sd"]]
    out = []
    for w, (t, vn), off, h, mx in itertools.product(L["window_s"], th, L["maker_offset"],
                                                     L["hold_s"], L["max_minute"]):
        out.append(Params(window_s=w, thresh=t, vol_norm=vn,
                          entry="taker" if off == 0 else "maker", maker_offset=off or 0.01,
                          exit="settle" if h is None else "time", hold_s=h or 300.0,
                          max_minute=mx))
    return out


_ARRS = None


def _init(which: str):
    global _ARRS
    arrs = load_arrays()
    _ARRS = {g: a for g, a in arrs.items() if (a["train"] if which == "train" else not a["train"])}


def _eval_chunk(ps: List[Params]) -> List[dict]:
    out = []
    n = len(_ARRS)
    for p in ps:
        tr = run(_ARRS, p)
        r = summarize(tr, n)
        r.update(p.asdict())
        r["label"] = p.label()
        out.append(r)
    return out


def search(which: str = "train", kind: str = "lattice") -> pd.DataFrame:
    ps = lattice() if kind == "lattice" else grid()
    # interleaved chunks keep the two workers balanced
    chunks = [ps[i::WORKERS * 40] for i in range(WORKERS * 40)]
    t0 = time.time()
    with Pool(WORKERS, initializer=_init, initargs=(which,)) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(_eval_chunk, chunks)):
            res += r
            print(f"\r  {which} {kind}: {len(res)}/{len(ps)} configs  {time.time() - t0:.0f}s", end="", flush=True)
    print()
    R = pd.DataFrame(res).sort_values("t_game", ascending=False, ignore_index=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    R.to_pickle(os.path.join(OUT_DIR, f"{kind}_{which}.pkl"))
    cols = ["label", "trades", "games_traded", "gross_c", "fee_c", "net_c", "pnl", "t_game", "win"]
    print(R[cols].head(15).to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"  configs with net > 0: {(R['net_c'] > 0).sum()} / {len(R)};  gross > 0: {(R['gross_c'] > 0).sum()}")
    return R


# ═══════════════════════════════════════════════════════════════════════════
# REPLAY (event-driven strategy through a simulated exchange)
# ═══════════════════════════════════════════════════════════════════════════

def replay_game(a: dict, p: Params) -> List[dict]:
    """Feed every print to a simulated exchange and every valid quote to
    ReverseMomentum, with the vectorised simulator's fill rules."""
    strat = ReverseMomentum(p, a["tip"])
    t, px, up, bid, ask, valid = a["t"], a["px"], a["up"], a["bid"], a["ask"], a["valid"]
    ioc: Optional[Tuple[Intent, float]] = None        # (intent, send time)
    rest: Optional[Tuple[Intent, float]] = None
    for k in range(len(t)):
        # 1. exchange: pending IOC / resting order against this print
        if ioc is not None and t[k] >= ioc[1] + p.latency_s:
            it = ioc[0]
            if up[k] == (it.side > 0):
                ok = it.tag != "entry" or (px[k] <= it.price + 1e-9 if it.side > 0 else px[k] >= it.price - 1e-9)
                ioc = None
                if ok:
                    fee = taker_fee(it.qty, px[k])
                    for nx in strat.on_fill(t[k], it, px[k], it.qty, fee):
                        if nx.tif == "gtc":
                            rest = (nx, t[k])
                else:
                    strat.on_unfilled(it)
        if rest is not None and rest[0].ttl_s is not None and t[k] >= rest[1] + rest[0].ttl_s:
            rest = None                                 # resting entry expired
        if rest is not None and t[k] >= rest[1] + p.latency_s:
            it = rest[0]
            through = px[k] < it.price - 1e-9 if it.side > 0 else px[k] > it.price + 1e-9
            if through:
                rest = None
                for nx in strat.on_fill(t[k], it, it.price, it.qty, maker_fee(it.qty, it.price)):
                    if nx.tif == "gtc":
                        rest = (nx, t[k])
        # 2. strategy sees the quote
        if valid[k]:
            for it in strat.on_quote(t[k], bid[k], ask[k]):
                if it.tif == "cancel":
                    rest = None
                elif it.tif == "ioc":
                    if it.tag != "entry":
                        it = Intent(it.side, it.qty, 0.0 if it.side < 0 else 1.0, "ioc", it.tag)
                    ioc = (it, t[k])
                else:
                    rest = (it, t[k])
    strat.settle(a["y"])
    return strat.trades


def replay(n: int = 40) -> None:
    arrs = load_arrays()
    games = sorted(arrs)[:: max(len(arrs) // n, 1)][:n]
    ps = [Params(), Params(entry="maker", maker_offset=0.02, exit="tpsl", hold_s=900),
          Params(window_s=30, thresh=0.05, exit="settle"),
          Params(window_s=180, thresh=3.0, vol_norm=True, exit="time", hold_s=900)]
    for p in ps:
        ev, vz = [], []
        for g in games:
            ev += [(g, round(tr["entry_t"], 3), tr["side"], round(tr["entry_px"], 4), round(tr["exit_px"], 4))
                   for tr in replay_game(arrs[g], p) if "exit_px" in tr]
            vz += [(g, round(tr["entry_t"], 3), tr["side"], round(tr["entry_px"], 4), round(tr["exit_px"], 4))
                   for tr in simulate(arrs[g], p)]
        se, sv = set(ev), set(vz)
        print(f"  {p.label():40s} event-driven {len(ev):4d} trades, vectorised {len(vz):4d}, "
              f"identical {len(se & sv):4d}  ({100 * len(se & sv) / max(len(se | sv), 1):.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "search"
    if cmd == "prep":
        prep()
    elif cmd == "replay":
        replay(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif cmd == "search":
        search(sys.argv[2] if len(sys.argv) > 2 else "train",
               sys.argv[3] if len(sys.argv) > 3 else "lattice")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
