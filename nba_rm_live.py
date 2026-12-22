"""
nba_rm_live.py
===============================================================================
Live / paper runner for the NBA reverse-momentum strategy (nba_rm_strategy.py).

For every KXNBAGAME game in progress it keeps one ReverseMomentum instance fed
with the combined HOME-YES touch from both teams' books:

    home bid = max(home YES bid, 1 - away YES ask)
    home ask = min(home YES ask, 1 - away YES bid)

An entry is routed to whichever book gives the better price (buying home =
buying home YES, or selling away YES); the exit and take-profit go to the same
ticker the position was opened on, so the position actually closes.

paper (default)  no orders.  IOCs fill at the current touch (up to touch
                 size); resting orders fill only when a print trades through
                 them, the backtest's fill rule.
--live           real orders: IOC limit orders for takes, post-only GTC for
                 resting orders.  Requires --confirm-live.  Client order ids
                 carry the prefix "rm-"; this process never touches other
                 strategies' orders.

Risk controls: --contracts per order, --max-games trading at once,
--max-loss (stop opening new positions once realised P&L today is below
-max-loss $).  Ctrl+C cancels resting orders; open positions are left to
settle unless --flatten is given.

    python nba_rm_live.py                     # paper, canonical params
    python nba_rm_live.py --config selected   # paper, train-selected params
    python nba_rm_live.py --config selected5  # paper, same but no entries before minute 5
    python nba_rm_live.py --contracts 20
    python nba_rm_live.py --live --confirm-live --contracts 10 --max-loss 50
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from kalshi_api import Kalshi, BASE_URL, PROJECT_DIR
from kalshi_api import MakerFeed, ORDER_PATH
from nba_rm_data import SERIES, TIP_OFFSET, _home_away
from nba_rm_strategy import (CONFIGS, DEFAULT, Params, ReverseMomentum, Intent, TIP_LAG_S,
                             taker_fee, maker_fee)

OUT_DIR = os.path.join(PROJECT_DIR, "nba_rm_cache", "live")
TRADES_CSV = os.path.join(OUT_DIR, "trades.csv")
CLIENT_PREFIX = "rm-"
LOOP_S = 0.25
DISCOVER_S = 300
STATUS_S = 60


# ═══════════════════════════════════════════════════════════════════════════
# GAMES
# ═══════════════════════════════════════════════════════════════════════════

class Game:
    def __init__(self, event: str, home_tk: str, away_tk: str, tip_s: float, p: Params) -> None:
        self.event, self.home_tk, self.away_tk = event, home_tk, away_tk
        self.tip_s = tip_s
        self.strat = ReverseMomentum(p, tip_s)
        self.pos: Dict[str, float] = {home_tk: 0.0, away_tk: 0.0}   # signed YES contracts
        self.entry_tk: Optional[str] = None
        self.realised = 0.0
        self.closed = False

    def home_quote(self, feed: MakerFeed) -> Optional[Tuple[float, float, float, float]]:
        """(bid, ask, bid_size, ask_size) in home-YES dollars from both books."""
        h, a = feed.touch(self.home_tk), feed.touch(self.away_tk)
        if h is None and a is None:
            return None
        cands_b, cands_a = [], []
        if h is not None:
            cands_b.append((h[0] / 100, h[1])); cands_a.append((h[2] / 100, h[3]))
        if a is not None:
            cands_b.append((1 - a[2] / 100, a[3])); cands_a.append((1 - a[0] / 100, a[1]))
        b = max(cands_b); k = min(cands_a)
        return b[0], k[0], b[1], k[1]

    def route(self, feed: MakerFeed, it: Intent) -> Tuple[str, int, float]:
        """(ticker, yes_side, yes_price) for a home-terms intent."""
        if it.tag == "entry":
            h, a = feed.touch(self.home_tk), feed.touch(self.away_tk)
            use_away = False
            if h is not None and a is not None:
                if it.side > 0:     # buying home: home ask vs 1 - away bid
                    use_away = (100 - a[0]) < h[2]
                else:               # selling home: home bid vs 1 - away ask
                    use_away = (100 - a[2]) > h[0]
            elif h is None:
                use_away = True
            tk = self.away_tk if use_away else self.home_tk
        else:
            tk = self.entry_tk or self.home_tk
        if tk == self.home_tk:
            return tk, it.side, it.price
        return tk, -it.side, 1 - it.price

    def to_home(self, tk: str, yes_px: float) -> float:
        return yes_px if tk == self.home_tk else 1 - yes_px


def discover(api: Kalshi, p: Params, have: Dict[str, Game]) -> Dict[str, Game]:
    """Open KXNBAGAME events whose game is in progress or tips within 20 min."""
    now = pd.Timestamp.now("UTC").tz_localize(None)
    out = dict(have)
    try:
        d = api.get("/events", {"series_ticker": SERIES, "status": "open",
                                "with_nested_markets": "true", "limit": 200})
    except Exception as e:
        print(f"  discover failed: {e}")
        return out
    for ev in d.get("events", []):
        et = ev["event_ticker"]
        ms = [m for m in ev.get("markets", []) if m.get("status") in ("active", "open")]
        if et in out or len(ms) != 2:
            continue
        exp = pd.Timestamp(ms[0]["expected_expiration_time"]).tz_convert("UTC").tz_localize(None)
        tip = exp - TIP_OFFSET
        if not (tip - pd.Timedelta(minutes=20) <= now <= exp + pd.Timedelta(hours=2)):
            continue
        teams = {m["ticker"].rsplit("-", 1)[-1]: m["ticker"] for m in ms}
        ha = _home_away(et, list(teams))
        if ha is None:
            continue
        g = Game(et, teams[ha[0]], teams[ha[1]], tip.timestamp() + TIP_LAG_S, p)
        out[et] = g
        print(f"  + {et}  home {ha[0]} away {ha[1]}  est. tip {pd.Timestamp(g.tip_s, unit='s')}Z")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# GATEWAYS
# ═══════════════════════════════════════════════════════════════════════════

class Order:
    __slots__ = ("cid", "oid", "game", "intent", "tk", "yes_side", "px", "qty", "filled",
                 "notional", "t", "state", "fee")

    def __init__(self, game: Game, it: Intent, tk: str, yes_side: int, px: float) -> None:
        self.cid = CLIENT_PREFIX + uuid.uuid4().hex[:20]
        self.oid: Optional[str] = None
        self.game, self.intent, self.tk, self.yes_side = game, it, tk, yes_side
        self.px = round(min(max(px, 0.01), 0.99), 2)
        self.qty = it.qty
        self.filled = 0.0
        self.notional = 0.0
        self.fee = 0.0
        self.t = time.time()
        self.state = "new"          # new -> live -> done


class Gateway:
    """Shared bookkeeping: orders, fills, and the events handed back to the loop."""

    def __init__(self, feed: MakerFeed) -> None:
        self.feed = feed
        self.lock = threading.RLock()
        self.orders: Dict[str, Order] = {}
        self.done: List[Order] = []          # finished orders for the loop to report
        feed.listener = self

    def working(self, game: Game) -> List[Order]:
        with self.lock:
            return [o for o in self.orders.values() if o.game is game and o.state != "done"]

    def _add_fill(self, o: Order, qty: float, yes_px: float, taker: bool) -> None:
        o.filled += qty
        o.notional += qty * yes_px
        fee = taker_fee(qty, yes_px) if taker else maker_fee(qty, yes_px)
        o.fee += fee
        o.game.pos[o.tk] += o.yes_side * qty
        o.game.realised -= fee

    def _finish(self, o: Order) -> None:
        if o.state != "done":
            o.state = "done"
            self.orders.pop(o.cid, None)
            self.done.append(o)

    def drain(self) -> List[Order]:
        with self.lock:
            d, self.done = self.done, []
        return d

    # listener hooks (MakerFeed); overridden where needed
    def on_trade(self, tk, c, cnt, taker_yes, ts_ms) -> None: ...
    def on_delta(self, *a) -> None: ...
    def on_fill(self, m: dict) -> None: ...


class PaperGateway(Gateway):
    mode = "paper"

    def send(self, o: Order) -> None:
        with self.lock:
            self.orders[o.cid] = o
            o.state = "live"
            if o.intent.tif == "ioc":
                t = self.feed.touch(o.tk)
                if t is not None:
                    bid, bsz, ask, asz = t[0] / 100, t[1], t[2] / 100, t[3]
                    if o.yes_side > 0 and ask <= o.px + 1e-9:
                        self._add_fill(o, min(o.qty, asz), ask, True)
                    elif o.yes_side < 0 and bid >= o.px - 1e-9:
                        self._add_fill(o, min(o.qty, bsz), bid, True)
                self._finish(o)

    def cancel(self, o: Order) -> None:
        with self.lock:
            self._finish(o)

    def on_trade(self, tk, c, cnt, taker_yes, ts_ms) -> None:
        px = c / 100
        with self.lock:
            for o in list(self.orders.values()):
                if o.tk != tk or o.intent.tif != "gtc" or o.state != "live":
                    continue
                through = px < o.px - 1e-9 if o.yes_side > 0 else px > o.px + 1e-9
                if through:
                    self._add_fill(o, min(o.qty - o.filled, cnt), o.px, False)
                    if o.filled >= o.qty - 1e-9:
                        self._finish(o)


class LiveGateway(Gateway):
    mode = "live"

    def __init__(self, feed: MakerFeed, api: Kalshi) -> None:
        super().__init__(feed)
        self.api = api
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.ioc_expect: Dict[str, float] = {}   # cid -> fill count reported by REST

    def _signed(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        headers = self.api._auth_headers(method, "/trade-api/v2" + path)
        headers["Content-Type"] = "application/json"
        r = self.api.session.request(method, BASE_URL + path, json=body, headers=headers, timeout=10)
        if r.status_code >= 400:
            raise requests.HTTPError(f"{r.status_code} {r.text[:300]}", response=r)
        return r.json() if r.content else {}

    def send(self, o: Order) -> None:
        with self.lock:
            self.orders[o.cid] = o
            o.state = "pending"
        self.pool.submit(self._send, o)

    def _send(self, o: Order) -> None:
        body = {"ticker": o.tk, "client_order_id": o.cid,
                "side": "bid" if o.yes_side > 0 else "ask",
                "count": f"{o.qty:.2f}", "price": f"{o.px:.4f}",
                "self_trade_prevention_type": "maker"}
        if o.intent.tif == "ioc":
            body["time_in_force"] = "immediate_or_cancel"
        else:
            body.update({"time_in_force": "good_till_canceled", "post_only": True,
                         "cancel_order_on_pause": True})
        try:
            r = self._signed("POST", ORDER_PATH, body)
        except Exception as e:
            print(f"      order rejected {o.tk} {body['side']} {o.px:.2f}: {e}")
            with self.lock:
                self._finish(o)
            return
        rr = r.get("order") or r
        with self.lock:
            o.oid = rr.get("order_id")
            o.state = "live"
            if o.intent.tif == "ioc":
                self.ioc_expect[o.cid] = float(rr.get("fill_count_fp") or rr.get("fill_count") or 0)
                self._maybe_finish_ioc(o)

    def _maybe_finish_ioc(self, o: Order) -> None:
        exp = self.ioc_expect.get(o.cid)
        if exp is not None and (o.filled >= exp - 1e-9 or time.time() - o.t > 5):
            self.ioc_expect.pop(o.cid, None)
            self._finish(o)

    def cancel(self, o: Order) -> None:
        if o.oid is None:
            return
        self.pool.submit(self._cancel, o)

    def _cancel(self, o: Order) -> None:
        q = f"?market_ticker={o.tk}&exchange_index=-1"
        try:
            self._signed("DELETE", f"{ORDER_PATH}/{o.oid}{q}")
        except Exception as e:
            print(f"      cancel {o.tk} {o.oid}: {e}")
        with self.lock:
            self._finish(o)

    def on_fill(self, m: dict) -> None:
        cid = m.get("client_order_id") or ""
        if not cid.startswith(CLIENT_PREFIX):
            return
        with self.lock:
            o = self.orders.get(cid)
            if o is None:
                return
            n = float(m.get("count_fp") or 0)
            px = float(m.get("yes_price_dollars") or 0)
            self._add_fill(o, n, px, bool(m.get("is_taker")))
            if o.intent.tif == "ioc":
                self._maybe_finish_ioc(o)
            elif o.filled >= o.qty - 1e-9:
                self._finish(o)

    def tick(self) -> None:
        with self.lock:
            for o in list(self.orders.values()):
                if o.intent.tif == "ioc" and o.state == "live":
                    self._maybe_finish_ioc(o)


# ═══════════════════════════════════════════════════════════════════════════
# LOOP
# ═══════════════════════════════════════════════════════════════════════════

TRADE_COLS = ["t", "config", "mode", "event", "side", "qty", "entry_t", "entry_px", "entry_fee",
              "entry_kind", "exit_t", "exit_px", "exit_fee", "exit_reason", "gross"]


def log_trade(row: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    new = not os.path.exists(TRADES_CSV)
    with open(TRADES_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


class Runner:
    def __init__(self, api: Kalshi, p: Params, live: bool, max_games: int, max_loss: float,
                 flatten: bool, config: str = "") -> None:
        self.api, self.p, self.live, self.config = api, p, live, config
        self.max_games, self.max_loss, self.flatten = max_games, max_loss, flatten
        self.feed = MakerFeed(api, want_fills=live)
        self.gw: Gateway = LiveGateway(self.feed, api) if live else PaperGateway(self.feed)
        self.games: Dict[str, Game] = {}
        self.order_of: Dict[int, Order] = {}      # id(intent) -> resting order
        self.stop = False

    def realised(self) -> float:
        return sum(g.realised for g in self.games.values())

    def subscribe(self) -> None:
        tks = {}
        for g in self.games.values():
            if not g.closed:
                tks[g.home_tk] = 0.0
                tks[g.away_tk] = 0.0
        if set(tks) != set(self.feed.strikes):
            self.feed.start("nba", tks)

    def execute(self, g: Game, it: Intent) -> None:
        if it.tif == "cancel":
            for o in self.gw.working(g):
                if o.intent.tag == it.tag and o.intent.tif == "gtc":
                    self.gw.cancel(o)
            return
        if it.tag == "entry":
            trading = sum(1 for x in self.games.values() if x.strat.pos.side != 0)
            if trading >= self.max_games or self.realised() < -self.max_loss:
                g.strat.on_unfilled(it)
                return
        tk, yes_side, yes_px = g.route(self.feed, it)
        if it.tag != "entry":                     # close what is actually held on that ticker
            it = replace(it, qty=abs(g.pos[tk]))
            if it.qty <= 0:
                g.strat.on_unfilled(it)
                return
        o = Order(g, it, tk, yes_side, yes_px)
        if it.tag == "entry":
            g.entry_tk = tk
        print(f"    {g.event} {it.tag:5s} {'BUY ' if yes_side > 0 else 'SELL'} {tk.rsplit('-', 1)[-1]} YES "
              f"{it.qty:g} @ {o.px:.2f} {it.tif}")
        self.gw.send(o)

    def report(self, o: Order) -> None:
        g, it = o.game, o.intent
        if o.filled <= 0:
            g.strat.on_unfilled(it)
            return
        px = g.to_home(o.tk, o.notional / o.filled)
        if it.tag == "entry":
            for nx in g.strat.on_fill(time.time(), it, px, o.filled, o.fee):
                self.execute(g, nx)
        else:
            # cash: closing trade on the same ticker
            tr = g.strat.trades[-1] if g.strat.trades else None
            if abs(g.pos[o.tk]) <= 1e-9:
                g.strat.on_fill(time.time(), it, px, o.filled, o.fee)
                if tr is not None:
                    gross = tr["side"] * (tr["exit_px"] - tr["entry_px"]) * tr["qty"]
                    g.realised += gross
                    row = dict(tr, event=g.event, mode=self.gw.mode, config=self.config,
                               gross=round(gross, 4),
                               t=pd.Timestamp.now("UTC").isoformat())
                    log_trade(row)
                    print(f"    {g.event} closed ({it.tag}) gross ${gross:+.2f}   realised today ${self.realised():+.2f}")

    def step(self) -> None:
        now = time.time()
        if isinstance(self.gw, LiveGateway):
            self.gw.tick()
        for o in self.gw.drain():
            self.report(o)
        for g in self.games.values():
            if g.closed:
                continue
            q = g.home_quote(self.feed)
            if q is None:
                continue
            for it in g.strat.on_quote(now, q[0], q[1]):
                self.execute(g, it)

    def close_finished(self) -> None:
        for g in self.games.values():
            if g.closed:
                continue
            try:
                m = self.api.get(f"/markets/{g.home_tk}")["market"]
            except Exception:
                continue
            if m.get("status") in ("closed", "settled", "finalized") and m.get("result") in ("yes", "no"):
                y = 1 if m["result"] == "yes" else 0
                for o in self.gw.working(g):
                    self.gw.cancel(o)
                if g.strat.pos.side != 0 and g.strat.trades:
                    tr = g.strat.trades[-1]
                    g.strat.settle(y)
                    gross = tr["side"] * (tr["exit_px"] - tr["entry_px"]) * tr["qty"]
                    g.realised += gross
                    log_trade(dict(tr, event=g.event, mode=self.gw.mode, config=self.config,
                                   gross=round(gross, 4),
                                   t=pd.Timestamp.now("UTC").isoformat()))
                g.closed = True
                print(f"  - {g.event} final (home {'won' if y else 'lost'})  game P&L ${g.realised:+.2f}")

    def run(self) -> None:
        print(f"nba_rm_live  mode={self.gw.mode}  params: {self.p.label()}  contracts={self.p.contracts}")
        last_disc = last_stat = 0.0
        while not self.stop:
            now = time.time()
            if now - last_disc > DISCOVER_S:
                self.games = discover(self.api, self.p, self.games)
                self.close_finished()
                self.subscribe()
                last_disc = now
            if now - last_stat > STATUS_S:
                act = [g for g in self.games.values() if not g.closed]
                print(f"  [{pd.Timestamp.now('UTC'):%H:%M:%S}Z] games {len(act)}  ws "
                      f"{'up' if self.feed.ready() else 'down'}  open positions "
                      f"{sum(1 for g in act if g.strat.pos.side)}  realised ${self.realised():+.2f}")
                last_stat = now
            if self.feed.ready():
                self.step()
            self.feed.changed.wait(LOOP_S)
            self.feed.changed.clear()
        self.shutdown()

    def shutdown(self) -> None:
        print("shutting down: cancelling resting orders")
        for g in self.games.values():
            for o in self.gw.working(g):
                if o.intent.tif == "gtc":
                    self.gw.cancel(o)
            if self.flatten and g.strat.pos.side != 0 and not g.closed:
                s = g.strat.pos.side
                q = g.home_quote(self.feed)
                if q:
                    lim = q[0] - 0.05 if s > 0 else q[1] + 0.05
                    self.execute(g, Intent(-s, g.strat.pos.qty, lim, "ioc", "time"))
        time.sleep(2)
        self.feed.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--config", choices=sorted(CONFIGS), default="canonical")
    ap.add_argument("--contracts", type=int, default=DEFAULT.contracts)
    ap.add_argument("--max-games", type=int, default=4)
    ap.add_argument("--max-loss", type=float, default=100.0)
    ap.add_argument("--flatten", action="store_true", help="take out open positions on shutdown")
    ap.add_argument("--params", type=str, default="", help="JSON overrides of Params fields")
    args = ap.parse_args()
    if args.live and not args.confirm_live:
        raise SystemExit("--live places real orders; add --confirm-live to proceed")
    p = replace(CONFIGS[args.config], contracts=args.contracts, **(json.loads(args.params) if args.params else {}))
    r = Runner(Kalshi(), p, args.live, args.max_games, args.max_loss, args.flatten, args.config)

    def _stop(signum, frame):
        r.stop = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    r.run()


if __name__ == "__main__":
    main()
