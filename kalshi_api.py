"""
kalshi_api.py
===============================================================================
Generic Kalshi plumbing shared by the nba_rm_*.py scripts: signed, rate-limited
REST reads (Kalshi), a threaded map (_pmap) and websocket order books plus
trades (LadderFeed, MakerFeed).  No strategy code.

Credentials are read from the environment or a local .env file (never commit
it; see .env.example):
    KALSHI_KEY_ID       API key id
    KALSHI_PRIVATE_KEY  path to the RSA private key, or the PEM text itself
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

BASE_URL        = "https://api.elections.kalshi.com/trade-api/v2"
ORDER_PATH      = "/portfolio/events/orders"
PROJECT_DIR     = os.path.dirname(os.path.abspath(__file__))
ENV_PATH        = os.path.join(PROJECT_DIR, ".env")
MAX_WORKERS     = 12           # concurrent HTTP requests
RATE_LIMIT_RPS  = 60.0         # global request budget
REQUEST_TIMEOUT = 25
MAX_RETRIES     = 7


class _ClientError(requests.RequestException):
    """A 4xx that is a definitive answer, not a transient failure."""


class _RateLimiter:
    """Global token bucket shared by every worker thread."""

    def __init__(self, rps: float) -> None:
        self.interval = 1.0 / rps
        self._lock = threading.Lock()
        self._next = time.monotonic()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            time.sleep(wait)

    def penalise(self, seconds: float) -> None:
        """Push the whole bucket back after a 429."""
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


def _load_private_key():
    """Load the RSA key referenced by .env (KALSHI_PRIVATE_KEY = path or PEM)."""
    key_id = os.environ.get("KALSHI_KEY_ID")
    pk_val = os.environ.get("KALSHI_PRIVATE_KEY")
    if not (key_id and pk_val):
        # fall back to reading .env directly so the script needs no dotenv
        if os.path.exists(ENV_PATH):
            for line in open(ENV_PATH):
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.strip().split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            key_id = os.environ.get("KALSHI_KEY_ID")
            pk_val = os.environ.get("KALSHI_PRIVATE_KEY")
    if not (key_id and pk_val):
        return None, None
    path = pk_val if os.path.isabs(pk_val) else os.path.join(PROJECT_DIR, pk_val)
    try:
        if os.path.isfile(path):
            data = open(path, "rb").read()
        else:
            data = pk_val.encode()
        return key_id, serialization.load_pem_private_key(data, password=None)
    except Exception:
        return None, None


class Kalshi:
    """Thin, thread-safe, rate-limited, retrying wrapper over the Kalshi API."""

    def __init__(self, rps: float = RATE_LIMIT_RPS) -> None:
        self._local = threading.local()
        self.calls = 0
        self.throttles = 0
        self.failures = 0
        self._lock = threading.Lock()
        self._rl = _RateLimiter(rps)
        self.key_id, self.private_key = _load_private_key()
        self.authed = self.private_key is not None
        if not self.authed:
            self._rl = _RateLimiter(5.0)   # unsigned reads are throttled hard

    def _auth_headers(self, method: str, path: str) -> Dict[str, str]:
        """Kalshi RSA-PSS request signing ."""
        if not self.authed:
            return {}
        ts = str(int(time.time() * 1000))
        msg = (ts + method + path.split("?")[0]).encode()
        sig = base64.b64encode(self.private_key.sign(
            msg,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                        salt_length=padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )).decode()
        return {"KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-SIGNATURE": sig,
                "KALSHI-ACCESS-TIMESTAMP": ts}

    @property
    def session(self) -> requests.Session:
        s = getattr(self._local, "s", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"Accept": "application/json"})
            self._local.s = s
        return s

    def get(self, path: str, params: Optional[dict] = None) -> dict:
        """
        Rate-limited GET.  Raises on definitive failure rather than returning
        an empty dict - a swallowed 429 silently punches holes in the series.
        """
        delay = 1.0
        for attempt in range(MAX_RETRIES):
            self._rl.acquire()
            try:
                full = "/trade-api/v2" + path
                r = self.session.get(BASE_URL + path, params=params,
                                     headers=self._auth_headers("GET", full),
                                     timeout=REQUEST_TIMEOUT)
                if r.status_code == 429:
                    retry_after = float(r.headers.get("Retry-After", 0) or 0)
                    pause = max(retry_after, delay) * (1 + 0.3 * np.random.rand())
                    with self._lock:
                        self.throttles += 1
                    self._rl.penalise(pause)      # slow every worker, not just us
                    time.sleep(pause)
                    delay = min(delay * 2, 30.0)
                    continue
                if 400 <= r.status_code < 500:
                    # A 404 just means that strike is not in this ladder -
                    # a normal, expected answer.  Never retry client errors.
                    with self._lock:
                        self.calls += 1
                    raise _ClientError(f"{r.status_code} {path}")
                r.raise_for_status()
                with self._lock:
                    self.calls += 1
                return r.json()
            except _ClientError:
                raise            # definitive answer - do not retry
            except requests.RequestException:
                if attempt == MAX_RETRIES - 1:
                    with self._lock:
                        self.failures += 1
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
        with self._lock:
            self.failures += 1
        raise RuntimeError(f"GET {path} exhausted retries")


def _pmap(fn, items, workers: int = MAX_WORKERS, label: str = ""):
    """Threaded map with a one-line progress counter."""
    out: List = [None] * len(items)
    done = [0]
    lock = threading.Lock()

    def wrap(i_item):
        i, item = i_item
        try:
            res = fn(item)
        except Exception:
            res = None
        out[i] = res
        with lock:
            done[0] += 1
            step = max(25, len(items) // 20)
            if label and (done[0] % step == 0 or done[0] == len(items)):
                sys.stdout.write(f"\r  {label}: {done[0]}/{len(items)}   ")
                sys.stdout.flush()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(wrap, enumerate(items)))
    if label:
        print()
    return out


class LadderFeed:
    """
    Full-depth order books for one event's markets, maintained from Kalshi's
    `orderbook_delta` websocket channel on a background thread.

    Kalshi books hold resting BIDS on each side: YES bids at p, and NO bids at
    q, which are YES asks at 1 - q.  So best YES bid = max(yes), best YES ask =
    1 - max(no), and touch depth is the quantity at those levels.  Prices are
    keyed in 1/10000 dollars so 1 - q never produces float-key mismatches.

    A snapshot REPLACES a market's book.  Each subscription carries a sequence
    number; on any gap, error or disconnect the books are discarded and the
    socket reconnects for fresh snapshots, so the strategy never trades from a
    book that has silently drifted.
    """

    WS_PATH = "/trade-api/ws/v2"

    def __init__(self, api: Kalshi) -> None:
        self.api = api
        self.url = BASE_URL.replace("https://", "wss://").replace("/trade-api/v2", self.WS_PATH)
        self.lock = threading.Lock()
        self.event: Optional[str] = None
        self.strikes: Dict[str, float] = {}
        self.yes: Dict[str, Dict[int, float]] = {}
        self.no: Dict[str, Dict[int, float]] = {}
        self.seq: Dict[int, int] = {}
        self.ws = None
        self.thread = None
        self.stop_flag = False
        self.connected = False
        self.resyncs = 0
        self.changed = threading.Event()     # set on every book update

    def start(self, event: str, strikes: Dict[str, float]) -> None:
        self.stop()
        with self.lock:
            self.event, self.strikes = event, dict(strikes)
            self.yes, self.no, self.seq = {}, {}, {}
        self.stop_flag = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag = True
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.thread, self.ws, self.connected = None, None, False

    def _loop(self) -> None:
        import websocket
        while not self.stop_flag:
            headers = self.api._auth_headers("GET", self.WS_PATH)
            self.ws = websocket.WebSocketApp(
                self.url, header=[f"{k}: {v}" for k, v in headers.items()],
                on_open=self._on_open, on_message=self._on_message,
                on_error=lambda ws, e: print(f"  [ws] error: {e}"),
                on_close=self._on_close)
            self.ws.run_forever(ping_interval=15, ping_timeout=10)
            if not self.stop_flag:
                time.sleep(2)            # back off, then reconnect for fresh snapshots

    def _on_open(self, ws) -> None:
        with self.lock:
            self.yes, self.no, self.seq = {}, {}, {}
            tickers = list(self.strikes)
        ws.send(json.dumps({"id": 1, "cmd": "subscribe",
                            "params": {"channels": ["orderbook_delta"],
                                       "market_tickers": tickers}}))
        self.connected = True

    def _on_close(self, ws, code=None, msg=None) -> None:
        self.connected = False
        with self.lock:
            self.yes, self.no, self.seq = {}, {}, {}

    def _resync(self, why: str) -> None:
        """Drop everything and reconnect; the next snapshots rebuild the books."""
        self.resyncs += 1
        print(f"  [ws] resync ({why})")
        self.connected = False
        with self.lock:
            self.yes, self.no, self.seq = {}, {}, {}
        try:
            self.ws.close()
        except Exception:
            pass

    @staticmethod
    def _key(price) -> int:
        return int(round(float(price) * 10000))

    def _on_message(self, ws, raw: str) -> None:
        try:
            data = json.loads(raw)
        except ValueError:
            return
        typ = data.get("type")
        if typ == "error":
            print(f"  [ws] server error: {data.get('msg')}")
            return
        if typ not in ("orderbook_snapshot", "orderbook_delta"):
            return
        sid, seq = data.get("sid"), data.get("seq")
        if sid is not None and seq is not None:
            last = self.seq.get(sid)
            if typ == "orderbook_delta" and last is not None and seq != last + 1:
                self._resync(f"sequence gap {last} -> {seq}")
                return
            self.seq[sid] = seq
        msg = data.get("msg") or {}
        tk = msg.get("market_ticker")
        if tk not in self.strikes:
            return
        with self.lock:
            if typ == "orderbook_snapshot":
                self.yes[tk] = {self._key(p): round(float(q), 2)
                                for p, q in (msg.get("yes_dollars_fp") or []) if float(q) > 0}
                self.no[tk] = {self._key(p): round(float(q), 2)
                               for p, q in (msg.get("no_dollars_fp") or []) if float(q) > 0}
                self.changed.set()
                return
            if tk not in self.yes:           # delta before snapshot: wait for snapshot
                return
            book = self.yes[tk] if msg.get("side") == "yes" else self.no[tk]
            k = self._key(msg.get("price_dollars"))
            # contracts trade in hundredths; rounding stops float dust accumulating
            q = round(book.get(k, 0.0) + float(msg.get("delta_fp") or 0), 2)
            if q > 0:
                book[k] = q
            else:
                book.pop(k, None)
        self.changed.set()

    def ready(self) -> bool:
        """Connected and holding a snapshot for every subscribed market."""
        with self.lock:
            return self.connected and len(self.yes) >= len(self.strikes) > 0


class MakerFeed(LadderFeed):
    """
    LadderFeed (full-depth books from `orderbook_delta`) plus the
    public `trade` channel and, in live mode, the private `fill` channel.
    Book deltas and prints are passed to `listener` (the paper queue model).
    """

    def __init__(self, api: Kalshi, want_fills: bool) -> None:
        super().__init__(api)
        self.want_fills = want_fills
        self.listener = None            # object with on_trade/on_delta/on_fill
        self.last_msg = 0.0

    def _on_open(self, ws) -> None:
        with self.lock:
            self.yes, self.no, self.seq = {}, {}, {}
            tickers = list(self.strikes)
        chans = ["orderbook_delta", "trade"] + (["fill"] if self.want_fills else [])
        ws.send(json.dumps({"id": 1, "cmd": "subscribe",
                            "params": {"channels": chans, "market_tickers": tickers}}))
        self.connected = True

    def _on_message(self, ws, raw: str) -> None:
        self.last_msg = time.time()
        head = raw[:40]
        if '"trade"' in head or '"fill"' in head:
            try:
                d = json.loads(raw)
            except ValueError:
                return
            m = d.get("msg") or {}
            if d.get("type") == "trade" and m.get("market_ticker") in self.strikes and self.listener:
                self.listener.on_trade(m["market_ticker"],
                                       int(round(float(m["yes_price_dollars"]) * 100)),
                                       float(m["count_fp"]), m.get("taker_side") == "yes",
                                       int(m.get("ts_ms") or 0))
            elif d.get("type") == "fill" and self.listener:
                self.listener.on_fill(m)
            return
        if '"orderbook_delta"' in head and self.listener is not None:
            try:
                d = json.loads(raw)
                m = d["msg"]
                tk = m["market_ticker"]
                c = int(round(float(m["price_dollars"]) * 100))
                side = m["side"]
                dq = float(m["delta_fp"])
                with self.lock:
                    book = (self.yes if side == "yes" else self.no).get(tk, {})
                    before = book.get(self._key(m["price_dollars"]), 0.0)
            except (ValueError, KeyError):
                before = None
            super()._on_message(ws, raw)
            if before is not None:
                self.listener.on_delta(tk, side, c, dq, before, int(m.get("ts_ms") or 0))
            return
        super()._on_message(ws, raw)

    def touch(self, tk: str) -> Optional[Tuple[int, float, int, float]]:
        with self.lock:
            yb, nb = self.yes.get(tk), self.no.get(tk)
            if not yb or not nb:
                return None
            kb, kn = max(yb), max(nb)
            return int(round(kb / 100)), yb[kb], 100 - int(round(kn / 100)), nb[kn]
