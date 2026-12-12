"""
bot.py - Crypto paper trading bot that runs continuously (24/7) on a cloud web host such as Koyeb.

- Background thread: tiny http.server on $PORT (default 8000) answering GET with 200 "OK" for health checks
- Main thread: every 2 seconds checks Alpaca positions and instantly closes any at -2% / +4%
- Worker thread: every 15 minutes runs the 8-coin momentum/volume scan, pulls CoinTelegraph RSS
  headlines, and asks Gemini (ONE call, automatic model fallback) for BUY / SELL / HOLD
- Risk rules: $1,000 virtual portfolio cap, $100 max per buy, 2% stop-loss, 4% take-profit
- Alpaca PAPER trading only (paper=True)

Required environment variables: ALPACA_KEY, ALPACA_SECRET, GEMINI_KEY
Optional: PORT (default 8000), GEMINI_MODELS (comma-separated model list override)
Dependencies: pip install alpaca-py google-genai pandas
"""

import os
import re
import sys
import threading
import time
import traceback
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from google import genai
from google.genai import types

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ALPACA_KEY = os.environ.get("ALPACA_KEY")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET")
GEMINI_KEY = os.environ.get("GEMINI_KEY")

if not (ALPACA_KEY and ALPACA_SECRET and GEMINI_KEY):
    sys.exit("Missing ALPACA_KEY, ALPACA_SECRET, or GEMINI_KEY environment variable.")

PAIRS = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD",
    "DOGE/USD", "AVAX/USD", "LINK/USD", "ADA/USD",
]

PORTFOLIO_CAP = 1000.0     # virtual total exposure cap (USD)
MAX_BUY_ORDER = 100.0      # max USD per buy order
STOP_LOSS_PCT = 0.02       # 2% stop-loss
TAKE_PROFIT_PCT = 0.04     # 4% take-profit
TOP_N = 3                  # number of top movers sent to Gemini
LOOKBACK_HOURS = 6
RECENT_BARS = 4            # last 4 x 15m bars (1 hour) used for volume surge
MIN_ORDER_NOTIONAL = 1.0   # Alpaca minimum notional for crypto

POSITION_CHECK_INTERVAL = 2    # seconds between stop-loss / take-profit checks
SCAN_INTERVAL = 900            # seconds between scanner + Gemini cycles (15 minutes)
HEARTBEAT_INTERVAL = 300       # seconds between "still alive" status logs
CLOSE_RETRY_SUCCESS = 30       # don't re-send a close for 30s after one was accepted
CLOSE_RETRY_FAILURE = 5        # retry a failed close after 5s

# Model fallback order. First model that answers wins; 429 (quota) and 404
# (model unavailable to your key) move on to the next one.
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
]
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODELS", "").split(",") if m.strip()] \
    or DEFAULT_MODELS

# Free public crypto RSS feeds. CoinTelegraph is first; CoinDesk only fills in
# if CoinTelegraph fails or returns fewer than HEADLINE_COUNT headlines.
RSS_FEEDS = [
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
]
HEADLINE_COUNT = 10

# --------------------------------------------------------------------------- #
# Clients and shared state
# --------------------------------------------------------------------------- #
trading = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=True)
crypto_data = CryptoHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
gemini = genai.Client(api_key=GEMINI_KEY)

# Serializes all position reads / order submissions between the main thread
# (stop-loss checks) and the scan worker thread (buys / sells from Gemini).
trade_lock = threading.Lock()
# {pair: monotonic time before which we won't send another close order}. Guarded by trade_lock.
close_cooldown = {}


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def to_pair(symbol: str) -> str:
    """Normalize 'BTCUSD' or 'BTC/USD' to 'BTC/USD'."""
    symbol = symbol.upper()
    if "/" in symbol:
        return symbol
    if symbol.endswith("USD"):
        return f"{symbol[:-3]}/USD"
    return symbol


# --------------------------------------------------------------------------- #
# Health check server (for Koyeb and similar hosts)
# --------------------------------------------------------------------------- #
class HealthHandler(BaseHTTPRequestHandler):
    def _respond(self, send_body: bool) -> None:
        body = b"OK"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def do_GET(self):
        self._respond(True)

    def do_HEAD(self):
        self._respond(False)

    def log_message(self, fmt, *args):  # silence per-request logs so health checks don't flood the dashboard
        pass


def start_health_server() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    threading.Thread(target=server.serve_forever, name="health-server", daemon=True).start()
    log(f"Health server listening on 0.0.0.0:{port}")


# --------------------------------------------------------------------------- #
# Positions and risk management
# --------------------------------------------------------------------------- #
def get_positions() -> dict:
    """Return {pair: position} for held positions within our universe."""
    held = {}
    for pos in trading.get_all_positions():
        pair = to_pair(pos.symbol)
        if pair in PAIRS and float(pos.qty) > 0:
            held[pair] = pos
    return held


def position_pnl_pct(pos) -> float:
    entry = float(pos.avg_entry_price)
    current = float(pos.current_price)
    return (current - entry) / entry if entry else 0.0


def total_exposure(positions: dict) -> float:
    return sum(abs(float(p.market_value)) for p in positions.values())


def sell_position(pair: str, pos, reason: str) -> bool:
    """Market-sell the whole position. Call with trade_lock held."""
    if time.monotonic() < close_cooldown.get(pair, 0):
        return False  # a close was just sent; wait for it to settle
    qty = float(getattr(pos, "qty_available", None) or pos.qty)
    if qty <= 0:
        close_cooldown[pair] = time.monotonic() + CLOSE_RETRY_FAILURE
        log(f"{pair}: nothing available to sell (a close order may already be working).")
        return False
    try:
        order = trading.submit_order(
            MarketOrderRequest(
                symbol=pair,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
            )
        )
        close_cooldown[pair] = time.monotonic() + CLOSE_RETRY_SUCCESS
        log(f"SELL {pair} qty={qty} ({reason}) -> order {order.id}")
        return True
    except Exception as e:
        close_cooldown[pair] = time.monotonic() + CLOSE_RETRY_FAILURE
        log(f"SELL failed for {pair}: {e}")
        return False


def buy_notional(pair: str, notional: float, reason: str) -> bool:
    """Market-buy a dollar amount. Call with trade_lock held."""
    notional = round(notional, 2)
    try:
        order = trading.submit_order(
            MarketOrderRequest(
                symbol=pair,
                notional=notional,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
            )
        )
        log(f"BUY {pair} ${notional} ({reason}) -> order {order.id}")
        return True
    except Exception as e:
        log(f"BUY failed for {pair}: {e}")
        return False


def check_stops(positions: dict) -> None:
    """Close any position at or beyond -2% (stop-loss) or +4% (take-profit). Call with trade_lock held."""
    now = time.monotonic()
    for pair in [p for p, t in close_cooldown.items() if t < now and p not in positions]:
        close_cooldown.pop(pair, None)  # position is gone; forget its cooldown

    for pair, pos in positions.items():
        pnl = position_pnl_pct(pos)
        if pnl <= -STOP_LOSS_PCT:
            sell_position(pair, pos, f"STOP-LOSS at {pnl * 100:+.2f}%")
        elif pnl >= TAKE_PROFIT_PCT:
            sell_position(pair, pos, f"TAKE-PROFIT at {pnl * 100:+.2f}%")


# --------------------------------------------------------------------------- #
# Market scan
# --------------------------------------------------------------------------- #
def scan_markets() -> list:
    """
    Fetch 15-minute bars for the last 6 hours and score each pair by:
        score = |% move over window| * relative volume surge
    where relative volume surge = mean volume of the last RECENT_BARS bars
    divided by the mean volume of the earlier bars.
    Returns a list of dicts sorted by score, descending.
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=LOOKBACK_HOURS)
    request = CryptoBarsRequest(
        symbol_or_symbols=PAIRS,
        timeframe=TimeFrame(15, TimeFrameUnit.Minute),
        start=start,
        end=end,
    )
    df = crypto_data.get_crypto_bars(request).df

    results = []
    for pair in PAIRS:
        try:
            bars = df.xs(pair, level="symbol").sort_index()
        except KeyError:
            log(f"{pair}: no bar data returned, skipping.")
            continue
        if len(bars) < RECENT_BARS + 2:
            log(f"{pair}: only {len(bars)} bars, skipping.")
            continue

        first_open = float(bars["open"].iloc[0])
        last_close = float(bars["close"].iloc[-1])
        pct_move = (last_close - first_open) / first_open * 100.0

        recent_vol = float(bars["volume"].iloc[-RECENT_BARS:].mean())
        base_vol = float(bars["volume"].iloc[:-RECENT_BARS].mean())
        vol_surge = recent_vol / base_vol if base_vol > 0 else 1.0

        score = abs(pct_move) * vol_surge
        results.append({
            "pair": pair,
            "price": last_close,
            "pct_move": pct_move,
            "vol_surge": vol_surge,
            "score": score,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    for r in results:
        log(f"SCAN {r['pair']}: move {r['pct_move']:+.2f}%, vol surge {r['vol_surge']:.2f}x, "
            f"score {r['score']:.2f}")
    return results


# --------------------------------------------------------------------------- #
# News headlines from public RSS feeds (stdlib only)
# --------------------------------------------------------------------------- #
def fetch_headlines(limit: int = HEADLINE_COUNT) -> list:
    """Fetch the latest crypto headlines. Tries each feed until `limit` are collected."""
    headlines, seen = [], set()
    for name, url in RSS_FEEDS:
        if len(headlines) >= limit:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (crypto-paper-bot)"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                root = ET.fromstring(resp.read())
            for item in root.iter("item"):
                title = (item.findtext("title") or "").strip()
                if not title or title.lower() in seen:
                    continue
                seen.add(title.lower())
                published = (item.findtext("pubDate") or "").strip()
                line = f"[{name}] {title[:200]}" + (f" ({published})" if published else "")
                headlines.append(line)
                if len(headlines) >= limit:
                    break
            log(f"NEWS: fetched headlines from {name} (total so far: {len(headlines)})")
        except Exception as e:
            log(f"NEWS: failed to fetch {name} RSS: {e}")
    return headlines[:limit]


# --------------------------------------------------------------------------- #
# Gemini decision: ONE call for all candidates, with model fallback
# --------------------------------------------------------------------------- #
# Line format requested from Gemini: "ACTION: BUY BTC/USD - short reason"
ACTION_RE = re.compile(
    r"^\s*[*`_\-\s]*ACTION:\s*(BUY|SELL|HOLD)\s+([A-Z0-9]{2,10}/?USD)\b\s*[-:\u2013\u2014]?\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_decisions(text: str) -> dict:
    """Return {pair: (action, reason)} parsed from Gemini's plain-text reply."""
    decisions = {}
    for action, pair, reason in ACTION_RE.findall(text or ""):
        pair = to_pair(pair)
        if pair not in decisions:  # first answer for a coin wins
            decisions[pair] = (
                action.upper(),
                reason.strip().lstrip("*`-:\u2013\u2014 ").rstrip("*` ") or "no reason given",
            )
    return decisions


def build_prompt(candidates: list, by_pair: dict, positions: dict,
                 exposure: float, headlines: list) -> str:
    coin_lines = []
    for pair in candidates:
        info = by_pair[pair]
        pos = positions.get(pair)
        if pos is not None:
            holding = (f"HELD (entry ${float(pos.avg_entry_price):.6g}, "
                       f"P&L {position_pnl_pct(pos) * 100:+.2f}%)")
        else:
            holding = "NOT HELD"
        coin_lines.append(
            f"- {pair}: price ${info['price']:.6g}, {LOOKBACK_HOURS}h move {info['pct_move']:+.2f}%, "
            f"volume surge {info['vol_surge']:.2f}x, {holding}"
        )

    news_block = "\n".join(f"- {h}" for h in headlines) if headlines else \
        "- (No headlines could be fetched this run; rely on the price/volume data only.)"

    return f"""You are a disciplined crypto trading analyst managing a small paper-trading portfolio.

Candidate coins (15-minute bar data):
{chr(10).join(coin_lines)}

Portfolio exposure: ${exposure:.2f} of ${PORTFOLIO_CAP:.0f} cap. Stop-loss (2%) and take-profit (4%) are handled elsewhere.

Latest crypto news headlines (your only news source; do not invent news beyond these):
{news_block}

For EACH candidate coin, decide BUY, SELL, or HOLD using the price action, volume surge,
and any relevant headlines above. Only answer SELL for coins marked HELD.

Respond with EXACTLY one line per candidate coin and nothing else, in this format:
ACTION: BUY BTC/USD - short reason
ACTION: SELL ETH/USD - short reason
ACTION: HOLD SOL/USD - short reason
Use the exact coin symbols listed above. Keep each reason under 25 words."""


def is_fallback_error(msg: str) -> bool:
    """Errors where trying a different model can help: quota (429) or model unavailable (404)."""
    m = msg.upper()
    return any(k in m for k in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "QUOTA"))


def is_transient_error(msg: str) -> bool:
    m = msg.upper()
    return any(k in m for k in ("500", "503", "UNAVAILABLE", "DEADLINE", "TIMEOUT", "OVERLOADED"))


def ask_gemini_once(prompt: str, expected: list) -> dict:
    """
    Make a single logical Gemini request, walking down GEMINI_MODELS on 429/404.
    Returns {pair: (action, reason)}; coins Gemini did not answer default to HOLD.
    """
    config = types.GenerateContentConfig(temperature=0.2)  # no search tool: plain text only
    decisions = {}

    for model in GEMINI_MODELS:
        for attempt in (1, 2):
            try:
                log(f"GEMINI: requesting decisions from {model} (attempt {attempt})")
                response = gemini.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                text = (response.text or "").strip()
                decisions = parse_decisions(text)
                if decisions:
                    log(f"GEMINI: {model} answered for {len(decisions)} coin(s).")
                    break
                log(f"GEMINI: {model} reply unparseable: {text[:200]!r}")
                break  # try the next model rather than burning quota on the same one
            except Exception as e:
                msg = str(e)
                log(f"GEMINI: {model} error: {msg[:300]}")
                if is_fallback_error(msg):
                    log(f"GEMINI: {model} unavailable/out of quota, falling back to next model.")
                    break
                if is_transient_error(msg) and attempt == 1:
                    time.sleep(5)
                    continue
                break
        if decisions:
            break
    else:
        log("GEMINI: all models failed; defaulting every coin to HOLD.")

    for pair in expected:
        decisions.setdefault(pair, ("HOLD", "no decision returned; defaulting to HOLD"))
    return decisions


# --------------------------------------------------------------------------- #
# 15-minute decision cycle (runs in a worker thread so stop checks never pause)
# --------------------------------------------------------------------------- #
def run_cycle() -> None:
    log("CYCLE: starting 15-minute scan + Gemini decision cycle")

    with trade_lock:
        positions = get_positions()

    scan = scan_markets()
    if not scan:
        log("CYCLE: no market data available, skipping.")
        return
    by_pair = {r["pair"]: r for r in scan}

    candidates = [r["pair"] for r in scan[:TOP_N]]
    for pair in positions:  # always include currently held positions
        if pair not in candidates and pair in by_pair:
            candidates.append(pair)
    log(f"CYCLE: candidates sent to Gemini: {', '.join(candidates) if candidates else 'none'}")
    if not candidates:
        return

    headlines = fetch_headlines()
    prompt = build_prompt(candidates, by_pair, positions, total_exposure(positions), headlines)
    decisions = ask_gemini_once(prompt, candidates)

    for pair in candidates:
        action, reason = decisions[pair]
        log(f"GEMINI {pair}: ACTION: {action} - {reason}")
        ordered = False

        with trade_lock:
            # Re-read positions: the stop-loss loop may have closed something while Gemini was thinking.
            positions = get_positions()
            exposure = total_exposure(positions)
            pos = positions.get(pair)

            if action == "BUY":
                remaining_cap = PORTFOLIO_CAP - exposure
                cash = float(trading.get_account().cash)
                notional = min(MAX_BUY_ORDER, remaining_cap, cash)
                if notional < MIN_ORDER_NOTIONAL:
                    log(f"{pair}: BUY skipped, portfolio cap or cash exhausted "
                        f"(exposure ${exposure:.2f}/${PORTFOLIO_CAP:.0f}).")
                else:
                    ordered = buy_notional(pair, notional, reason)
            elif action == "SELL":
                if pos is None:
                    log(f"{pair}: SELL ignored, no position held.")
                else:
                    ordered = sell_position(pair, pos, reason)

        if ordered:
            time.sleep(2)  # let the fill register before the next coin's cap check

    with trade_lock:
        final_positions = get_positions()
    log(f"CYCLE: done. Exposure ${total_exposure(final_positions):.2f} / ${PORTFOLIO_CAP:.0f}, "
        f"open positions: {', '.join(final_positions) or 'none'}")


def safe_run_cycle() -> None:
    try:
        run_cycle()
    except Exception as e:
        log(f"CYCLE: unexpected error: {e}\n{traceback.format_exc()}")


# --------------------------------------------------------------------------- #
# Main: health server + 2-second position watchdog + 15-minute scheduler
# --------------------------------------------------------------------------- #
def main() -> None:
    start_health_server()
    log("Bot starting (Alpaca PAPER trading).")
    log(f"Gemini model order: {', '.join(GEMINI_MODELS)}")

    try:
        account = trading.get_account()
        log(f"Connected to Alpaca PAPER account. Equity ${float(account.equity):.2f}, "
            f"cash ${float(account.cash):.2f}")
    except Exception as e:
        log(f"Could not read Alpaca account at startup (will keep retrying in the loop): {e}")

    next_scan = time.monotonic()  # first scan runs immediately
    next_heartbeat = time.monotonic() + HEARTBEAT_INTERVAL
    scan_thread = None
    consecutive_errors = 0

    while True:
        loop_start = time.monotonic()
        try:
            with trade_lock:
                positions = get_positions()
                check_stops(positions)
            consecutive_errors = 0

            if loop_start >= next_heartbeat:
                log(f"HEARTBEAT: {len(positions)} open position(s) "
                    f"[{', '.join(positions) or 'none'}], exposure ${total_exposure(positions):.2f} "
                    f"/ ${PORTFOLIO_CAP:.0f}")
                next_heartbeat = loop_start + HEARTBEAT_INTERVAL

            if loop_start >= next_scan:
                if scan_thread is not None and scan_thread.is_alive():
                    log("CYCLE: previous cycle still running, skipping this slot.")
                else:
                    scan_thread = threading.Thread(target=safe_run_cycle, name="scan-cycle", daemon=True)
                    scan_thread.start()
                next_scan = loop_start + SCAN_INTERVAL

        except Exception as e:
            consecutive_errors += 1
            log(f"WATCHDOG: error checking positions ({consecutive_errors} in a row): {e}")

        if consecutive_errors:
            time.sleep(min(POSITION_CHECK_INTERVAL * (consecutive_errors + 1), 30))  # back off on API trouble
        else:
            time.sleep(max(0.0, POSITION_CHECK_INTERVAL - (time.monotonic() - loop_start)))


if __name__ == "__main__":
    main()
