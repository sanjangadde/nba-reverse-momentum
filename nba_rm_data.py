"""
nba_rm_data.py
===============================================================================
Data layer for the NBA reverse-momentum study (nba_rm_*.py).

Pulls every settled KXNBAGAME market (one market per team, two per game) and
the 1-minute candles covering each game, then folds the two books into one
per-game panel quoted in HOME-team win probability.

    nba_rm_cache/markets.pkl   one row per market (both sides of every game)
    nba_rm_cache/candles.pkl   raw 1-min candles, both markets
    nba_rm_cache/panel.pkl     one row per (game, minute):
        game, ts (candle end, unix s), m (minutes since estimated tip),
        bid / ask   best HOME-YES quote, combining the home book with the
                    away book (home YES ask = min(home ask, 1 - away bid))
        mid, spr, vol (contracts, both books), y (1 if home won)
    nba_rm_cache/tape.pkl      every print, both books, in HOME-YES terms:
                               game, t_ms, px, size, taker_up
    nba_rm_cache/games.pkl     one row per game: tip, close, home, away, y,
                               season, playoff, pregame mid, volume

The game clock is not in the Kalshi data.  Tip-off is estimated as
expected_expiration_time - 3h (Kalshi sets the expected expiry 3h after the
scheduled start); `check_tip` verifies this against the jump in in-play
volatility.

Fees: KXNBAGAME is fee_type "quadratic_with_maker_fees":
    taker  ceil(0.07   * C * P * (1-P)) cents per order
    maker  ceil(0.0175 * C * P * (1-P)) cents per order

USAGE
------------------------------------------------------------------------------
    python nba_rm_data.py markets
    python nba_rm_data.py candles
    python nba_rm_data.py panel
    python nba_rm_data.py trades      (fetch + build tape)
    python nba_rm_data.py all
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
import pandas as pd

from kalshi_api import Kalshi, _pmap, PROJECT_DIR

SERIES      = "KXNBAGAME"
CACHE_DIR   = os.path.join(PROJECT_DIR, "nba_rm_cache")
MARKETS_PKL = os.path.join(CACHE_DIR, "markets.pkl")
CANDLES_PKL = os.path.join(CACHE_DIR, "candles.pkl")
PANEL_PKL   = os.path.join(CACHE_DIR, "panel.pkl")
GAMES_PKL   = os.path.join(CACHE_DIR, "games.pkl")
TRADES_PKL  = os.path.join(CACHE_DIR, "trades.pkl")
TAPE_PKL    = os.path.join(CACHE_DIR, "tape.pkl")

TIP_OFFSET  = pd.Timedelta(hours=3)     # expected_expiration - tip
PRE_MIN     = 60                         # minutes of pre-game book kept
WORKERS     = 16


def _utc(x) -> pd.Timestamp:
    return pd.Timestamp(x).tz_convert("UTC").tz_localize(None)


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ═══════════════════════════════════════════════════════════════════════════
# MARKETS
# ═══════════════════════════════════════════════════════════════════════════

def _list(api: Kalshi, path: str, params: dict) -> List[dict]:
    out, cur = [], None
    for _ in range(200):
        p = dict(params, limit=1000)
        if cur:
            p["cursor"] = cur
        d = api.get(path, p)
        out += d.get("markets", [])
        cur = d.get("cursor")
        if not cur or not d.get("markets"):
            break
    return out


def fetch_markets(api: Kalshi) -> pd.DataFrame:
    hist = _list(api, "/historical/markets", {"series_ticker": SERIES})
    live = _list(api, "/markets", {"series_ticker": SERIES, "status": "settled"})
    rows = []
    for src, ms in (("hist", hist), ("live", live)):
        for m in ms:
            if m.get("result") not in ("yes", "no"):
                continue
            rows.append({
                "ticker": m["ticker"], "game": m["event_ticker"], "src": src,
                "team": m["ticker"].rsplit("-", 1)[-1],
                "title": m.get("title", ""), "rules": m.get("rules_primary", ""),
                "exp": _utc(m["expected_expiration_time"]),
                "close": _utc(m["close_time"]),
                "open": _utc(m["open_time"]),
                "volume": _f(m.get("volume_fp")),
                "y": 1 if m["result"] == "yes" else 0,
            })
    df = pd.DataFrame(rows).drop_duplicates("ticker", keep="first")
    # keep only clean two-market games with exactly one winner
    g = df.groupby("game").agg(n=("ticker", "size"), w=("y", "sum"))
    ok = g[(g["n"] == 2) & (g["w"] == 1)].index
    df = df[df["game"].isin(ok)].sort_values(["exp", "ticker"], ignore_index=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    df.to_pickle(MARKETS_PKL)
    print(f"  {df['game'].nunique()} games, {len(df)} markets "
          f"({(df['src'] == 'hist').sum()} historical)   {df['exp'].min()} -> {df['exp'].max()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# CANDLES
# ═══════════════════════════════════════════════════════════════════════════

def _parse(c: dict) -> list:
    """Handles the live (`*_dollars`) and historical schemas."""
    def g(block, k):
        b = c.get(block) or {}
        return _f(b.get(k + "_dollars", b.get(k)))
    vol = c.get("volume_fp", c.get("volume"))
    return [int(c["end_period_ts"]),
            g("yes_bid", "close"), g("yes_ask", "close"),
            g("yes_bid", "low"), g("yes_ask", "high"),
            g("price", "close"), _f(vol) if vol not in (None, "") else 0.0]


CANDLE_COLS = ["ticker", "ts", "bid", "ask", "bid_lo", "ask_hi", "px", "vol"]


def fetch_candles(api: Kalshi, markets: pd.DataFrame) -> pd.DataFrame:
    done = pd.read_pickle(CANDLES_PKL) if os.path.exists(CANDLES_PKL) else pd.DataFrame()
    have = set(done["ticker"].unique()) if len(done) else set()
    todo = markets[~markets["ticker"].isin(have)]
    print(f"  candles: {len(have)} markets cached, {len(todo)} to fetch")

    def one(r):
        tip = r.exp - TIP_OFFSET
        start = int((tip - pd.Timedelta(minutes=PRE_MIN)).timestamp())
        end = int((max(r.close, r.exp) + pd.Timedelta(minutes=5)).timestamp())
        path = (f"/historical/markets/{r.ticker}/candlesticks" if r.src == "hist"
                else f"/series/{SERIES}/markets/{r.ticker}/candlesticks")
        try:
            cs = api.get(path, {"start_ts": start, "end_ts": end,
                                "period_interval": 1}).get("candlesticks", [])
        except Exception:
            return None
        return [(r.ticker, *_parse(c)) for c in cs]

    rows = []
    jobs = list(todo.itertuples())
    CH = 1000
    for i in range(0, len(jobs), CH):
        res = _pmap(one, jobs[i:i + CH], workers=WORKERS,
                    label=f"candles {min(i + CH, len(jobs))}/{len(jobs)}")
        for r in res:
            if r:
                rows.extend(r)
        df = pd.DataFrame(rows, columns=CANDLE_COLS)
        df = pd.concat([done, df], ignore_index=True).drop_duplicates(["ticker", "ts"])
        df.to_pickle(CANDLES_PKL)
    df = pd.read_pickle(CANDLES_PKL)
    print(f"  {len(df):,} candles, {df['ticker'].nunique()} markets   api calls {api.calls}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# TRADES
# ═══════════════════════════════════════════════════════════════════════════

def fetch_trades(api: Kalshi, markets: pd.DataFrame) -> pd.DataFrame:
    """Every print from 10 min before the estimated tip to market close.
    Stored per market in HOME-YES terms after `build_tape`."""
    done = pd.read_pickle(TRADES_PKL) if os.path.exists(TRADES_PKL) else pd.DataFrame()
    have = set(done["ticker"].unique()) if len(done) else set()
    todo = markets[~markets["ticker"].isin(have)]
    print(f"  trades: {len(have)} markets cached, {len(todo)} to fetch")

    def one(r):
        tip = r.exp - TIP_OFFSET
        p0 = {"ticker": r.ticker, "limit": 1000,
              "min_ts": int((tip - pd.Timedelta(minutes=10)).timestamp()),
              "max_ts": int((max(r.close, r.exp) + pd.Timedelta(minutes=5)).timestamp())}
        path = "/historical/trades" if r.src == "hist" else "/markets/trades"
        ts, px, sz, ty, cur = [], [], [], [], None
        for _ in range(400):
            p = dict(p0, cursor=cur) if cur else p0
            try:
                d = api.get(path, p)
            except Exception:
                return None
            for t in d.get("trades", []):
                ts.append(t["created_time"])
                px.append(t.get("yes_price_dollars") or t.get("yes_price"))
                sz.append(t.get("count_fp") or t.get("count") or 0)
                ty.append(t.get("taker_side", "") == "yes")
            cur = d.get("cursor")
            if not cur or not d.get("trades"):
                break
        if not ts:
            return None
        return pd.DataFrame({
            "ticker": r.ticker,
            "t_ms": pd.to_datetime(ts, format="ISO8601").as_unit("ms").asi8,
            "px": np.asarray(px, dtype=np.float32),
            "size": np.asarray(sz, dtype=np.float32),
            "taker_yes": np.asarray(ty, dtype=bool)})

    jobs = list(todo.itertuples())
    parts = [done] if len(done) else []
    CH = 400
    for i in range(0, len(jobs), CH):
        res = _pmap(one, jobs[i:i + CH], workers=WORKERS,
                    label=f"trades {min(i + CH, len(jobs))}/{len(jobs)}")
        parts += [r for r in res if r is not None]
        df = pd.concat(parts, ignore_index=True)
        df["ticker"] = df["ticker"].astype("category")
        df.to_pickle(TRADES_PKL)
        parts = [df]
    df = pd.read_pickle(TRADES_PKL)
    print(f"  {len(df):,} trades, {df['ticker'].nunique()} markets   api calls {api.calls}")
    return df


def build_tape(markets: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Both books' prints in HOME-YES terms, sorted per game.
    taker_up = the aggressor pushed home-win probability up."""
    G = pd.read_pickle(GAMES_PKL)
    side = {}
    for r in G.itertuples():
        side[r.tk_home] = (r.game, True)
        side[r.tk_away] = (r.game, False)
    tk = trades["ticker"].astype(str)
    keep = tk.isin(side.keys()).values
    T = trades[keep]
    tk = tk[keep]
    game = tk.map(lambda t: side[t][0])
    home = tk.map(lambda t: side[t][1]).values
    px = np.where(home, T["px"].values, 1 - T["px"].values).astype(np.float32)
    up = np.where(home, T["taker_yes"].values, ~T["taker_yes"].values)
    tape = pd.DataFrame({"game": pd.Categorical(game.values), "t_ms": T["t_ms"].values,
                         "px": px, "size": T["size"].values, "taker_up": up})
    tape = tape.sort_values(["game", "t_ms"], ignore_index=True)
    tape.to_pickle(TAPE_PKL)
    print(f"  tape: {len(tape):,} prints, {tape['game'].nunique()} games")
    return tape


# ═══════════════════════════════════════════════════════════════════════════
# PANEL
# ═══════════════════════════════════════════════════════════════════════════

def _home_away(game: str, teams: List[str]) -> Optional[tuple]:
    """Event ticker ends in AWAYHOME (e.g. KXNBAGAME-26JAN31SASCHA)."""
    code = game.split("-", 1)[1][7:]
    for a in teams:
        if code.startswith(a) and code[len(a):] in teams:
            return code[len(a):], a
    return None


def _season(t: pd.Timestamp) -> str:
    y = t.year if t.month >= 8 else t.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def build_panel(markets: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    games = []
    for game, g in markets.groupby("game"):
        ha = _home_away(game, list(g["team"]))
        if ha is None:
            continue
        home, away = ha
        h = g[g["team"] == home].iloc[0]
        a = g[g["team"] == away].iloc[0]
        games.append({"game": game, "home": home, "away": away,
                      "tk_home": h.ticker, "tk_away": a.ticker,
                      "tip": h.exp - TIP_OFFSET, "close": h.close, "exp": h.exp,
                      "y": int(h.y), "volume": h.volume + a.volume,
                      "title": h.title})
    G = pd.DataFrame(games)
    G["season"] = G["tip"].map(_season)
    G["playoff"] = G["title"].str.match(r"^(Game \d|.*Play-?In)", case=False)
    G["preseason"] = G["title"].str.contains("preseason", case=False) | (
        G["tip"].dt.month.isin([9]) | ((G["tip"].dt.month == 10) & (G["tip"].dt.day < 20)))

    c = candles.set_index("ticker")
    parts = []
    for r in G.itertuples():
        if r.tk_home not in c.index or r.tk_away not in c.index:
            continue
        H = c.loc[[r.tk_home]].set_index("ts")
        A = c.loc[[r.tk_away]].set_index("ts")
        J = H.join(A, how="outer", lsuffix="_h", rsuffix="_a").sort_index()
        # quotes persist until changed; volume does not
        for k in ("bid_h", "ask_h", "bid_a", "ask_a", "bid_lo_h", "ask_hi_h",
                  "bid_lo_a", "ask_hi_a"):
            J[k] = J[k].ffill()
        J = J.fillna({"vol_h": 0.0, "vol_a": 0.0})
        # an empty side shows bid 0 / ask 1; combining handles it naturally
        bid = np.fmax(J["bid_h"].values, 1 - J["ask_a"].values)
        ask = np.fmin(J["ask_h"].values, 1 - J["bid_a"].values)
        # worst intra-minute quotes, for the latency stress test
        bid_lo = np.fmax(J["bid_lo_h"].values, 1 - J["ask_hi_a"].values)
        ask_hi = np.fmin(J["ask_hi_h"].values, 1 - J["bid_lo_a"].values)
        P = pd.DataFrame({
            "game": r.game, "ts": J.index.values.astype(np.int64),
            "bid": bid, "ask": ask, "bid_lo": bid_lo, "ask_hi": ask_hi,
            "vol": (J["vol_h"] + J["vol_a"]).values})
        P = P.dropna(subset=["bid", "ask"])
        P = P[(P["ask"] > P["bid"]) & (P["bid"] >= 0) & (P["ask"] <= 1)]
        P["m"] = (P["ts"] - int(r.tip.timestamp())) / 60.0
        P["y"] = r.y
        parts.append(P)
    panel = pd.concat(parts, ignore_index=True)
    panel["mid"] = 0.5 * (panel["bid"] + panel["ask"])
    panel["spr"] = panel["ask"] - panel["bid"]
    for k in ("bid", "ask", "bid_lo", "ask_hi", "mid", "spr", "m"):
        panel[k] = panel[k].astype(np.float32)
    panel["game"] = panel["game"].astype("category")

    pre = (panel[(panel["m"] > -15) & (panel["m"] <= 0)]
           .groupby("game", observed=True)["mid"].median())
    G["pre_mid"] = G["game"].map(pre)
    G = G[G["game"].isin(panel["game"].unique())].sort_values("tip", ignore_index=True)
    G.to_pickle(GAMES_PKL)
    panel.to_pickle(PANEL_PKL)
    print(f"  panel: {len(panel):,} rows, {len(G)} games  "
          f"(seasons {G['season'].value_counts().sort_index().to_dict()}, "
          f"playoff {int(G['playoff'].sum())}, preseason {int(G['preseason'].sum())})")
    return panel


def check_tip(panel: pd.DataFrame) -> pd.Series:
    """Median |1-min mid change| by minute relative to the estimated tip;
    in-play volatility should switch on at m ~ 0."""
    P = panel.sort_values(["game", "ts"])
    P["dm"] = P.groupby("game", observed=True)["mid"].diff().abs()
    b = P[(P["m"] >= -30) & (P["m"] <= 180)]
    return b.groupby(b["m"].round())["dm"].mean()


def load():
    return pd.read_pickle(PANEL_PKL), pd.read_pickle(GAMES_PKL)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    api = Kalshi() if cmd in ("markets", "candles", "trades", "all") else None
    if cmd in ("markets", "all"):
        fetch_markets(api)
    if cmd in ("candles", "all"):
        fetch_candles(api, pd.read_pickle(MARKETS_PKL))
    if cmd in ("panel", "all"):
        build_panel(pd.read_pickle(MARKETS_PKL), pd.read_pickle(CANDLES_PKL))
        s = check_tip(pd.read_pickle(PANEL_PKL))
        print("  mean |dmid| by minute vs estimated tip:")
        print("   ", {int(k): round(float(v) * 100, 2) for k, v in s.items() if k % 5 == 0 or -5 <= k <= 5})
    if cmd in ("trades", "all"):
        fetch_trades(api, pd.read_pickle(MARKETS_PKL))
    if cmd in ("tape", "trades", "all"):
        build_tape(pd.read_pickle(MARKETS_PKL), pd.read_pickle(TRADES_PKL))


if __name__ == "__main__":
    main()
