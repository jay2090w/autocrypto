"""
bot.py - Crypto paper trading bot built for GitHub Actions: runs continuously for up to 5 hours per job,
then exits cleanly so the next scheduled run takes over. Positions live on Alpaca.

- Main loop: every 2 seconds checks Alpaca positions and manages exits:
    * hard stop-loss at -1.8%
    * trailing stop: arms at +1.5% profit, then sells if profit falls 1.2 points below its peak
- Every 15 minutes (worker thread): 8-coin scan on 15-minute bars with a trend/momentum entry filter
    (price > 20-period SMA, 14-period RSI between 45 and 68, not up more than 5% in 6h), CoinTelegraph
    RSS headlines, and ONE Gemini call (automatic model fallback) for BUY / SELL / HOLD
- Position sizing: max $250 per buy, max 3 open positions, $1,000 virtual portfolio cap
- 60-minute re-buy cooldown after any sell / stop-out of a symbol
- Alpaca PAPER trading only (paper=True)
- Right before exiting, dispatches the next GitHub Actions run of bot.yml via the REST API

Required environment variables: ALPACA_KEY, ALPACA_SECRET, GEMINI_KEY
For the auto-handoff (set automatically/by the workflow on GitHub Actions): GITHUB_TOKEN, GITHUB_REPOSITORY
Optional: RUN_SECONDS (default 18000 = 5 hours), GEMINI_MODELS (comma-separated model list override),
          DISPATCH_REF (branch to dispatch on, default "main")
Dependencies: pip install alpaca-py google-genai pandas
"""

import json
import math
import os
import re
import signal
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest
from google import genai
from google.genai import types

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ALPACA_KEY = os.environ.get("ALPACA_KEY")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET")
GEMINI_KEY = os.environ.get("GEMINI_KEY")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")            # used only for the next-run dispatch
GITHUB_REPOSITORY = os.environ.get("GITHUB_REPOSITORY")  # "owner/repo"

if not (ALPACA_KEY and ALPACA_SECRET and GEMINI_KEY):
    sys.exit("Missing ALPACA_KEY, ALPACA_SECRET, or GEMINI_KEY environment variable.")

PAIRS = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD",
    "DOGE/USD", "AVAX/USD", "LINK/USD", "ADA/USD",
]

# --- Portfolio / sizing ---
PORTFOLIO_CAP = 1000.0     # virtual total exposure cap (USD)
MAX_ORDER_USD = 250.0      # max USD per buy order
MAX_OPEN_POSITIONS = 3     # at most 3 open positions at once
MIN_ORDER_NOTIONAL = 1.0   # Alpaca minimum notional for crypto

# --- Exits (fractions of entry price: 0.018 = 1.8%) ---
STOP_LOSS_PCT = 0.018          # hard initial stop-loss at -1.8%
TRAIL_ACTIVATE_PCT = 0.015     # trailing stop arms once profit reaches +1.5%
TRAIL_GAP_PCT = 0.012          # sell if profit falls 1.2 points below its peak (peak +3.5% -> sell at +2.3%)
COOLDOWN_SECONDS = 3600        # no re-buy of a symbol within 60 minutes of selling it
EPS = 1e-9                     # float tolerance so exact boundary values (e.g. -1.8%) trigger as intended

# --- Entry filter / scanner ---
TOP_N = 3                      # number of top-ranked eligible coins sent to Gemini
SMA_PERIOD = 20                # 20-period SMA on 15-minute bars
RSI_PERIOD = 14                # 14-period RSI on 15-minute bars
RSI_MIN = 45.0                 # strong enough momentum...
RSI_MAX = 68.0                 # ...but not overbought
MAX_6H_PUMP_PCT = 5.0          # ignore coins already up more than 5% in the last 6 hours
LOOKBACK_HOURS = 6             # window for % move and volume surge
INDICATOR_LOOKBACK_HOURS = 12  # bars fetched, so SMA/RSI have enough history to warm up
RECENT_BARS = 4                # last 4 x 15m bars (1 hour) used for volume surge

# --- Loop timing ---
POSITION_CHECK_INTERVAL = 2    # seconds between stop-loss / trailing-stop checks
SCAN_INTERVAL = 900            # seconds between scanner + Gemini cycles (15 minutes)
HEARTBEAT_INTERVAL = 300       # seconds between "still alive" status logs
MAX_RUNTIME = int(os.environ.get("RUN_SECONDS", "18000"))  # run for up to 5 hours, then exit cleanly
MIN_TIME_FOR_NEW_CYCLE = 120   # don't start a new scan cycle with less than this many seconds left
SHUTDOWN_JOIN_TIMEOUT = 120    # on exit, wait up to this long for an in-flight cycle to finish
CLOSE_RETRY_SUCCESS = 30       # don't re-send a close for 30s after one was accepted
CLOSE_RETRY_FAILURE = 5        # retry a failed close after 5s

# --- Auto-handoff to the next GitHub Actions run ---
WORKFLOW_FILE = "bot.yml"                                # workflow file to dispatch
DISPATCH_REF = os.environ.get("DISPATCH_REF", "main")    # branch to run the workflow on
DISPATCH_ATTEMPTS = 3                                    # retries for network errors / 5xx only
MIN_RUNTIME_FOR_ERROR_DISPATCH = 60  # after a crash, only hand off if we ran at least this long (no crash loops)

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
# (stop checks) and the scan worker thread (buys / sells from Gemini).
trade_lock = threading.Lock()

# Everything below is guarded by trade_lock when written.
close_cooldown = {}   # {pair: monotonic time before which we won't re-send a close order}
peak_profit = {}      # {pair: highest unrealized profit fraction seen while open} (in memory)
trail_armed = set()   # pairs whose trailing stop is active
sell_cooldown = {}    # {pair: unix time of last sell}; blocks re-buying for COOLDOWN_SECONDS

# Set by SIGTERM/SIGINT (e.g. a cancelled workflow) to stop the main loop promptly.
stop_event = threading.Event()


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
# Positions, exits, and cooldown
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


def cooldown_remaining(pair: str) -> float:
    """Seconds left before `pair` may be bought again (0 if free)."""
    ts = sell_cooldown.get(pair)
    if ts is None:
        return 0.0
    return max(0.0, COOLDOWN_SECONDS - (time.time() - ts))


def seed_cooldowns_from_history() -> None:
    """
    The in-memory cooldown dict is empty at the start of every job, so rebuild it from Alpaca's
    recent filled SELL orders. This keeps the 60-minute rule intact across the 5-hour handoff.
    """
    try:
        after = datetime.now(timezone.utc) - timedelta(seconds=COOLDOWN_SECONDS + 300)
        orders = trading.get_orders(filter=GetOrdersRequest(
            status=QueryOrderStatus.CLOSED, after=after, limit=500,
        ))
        for o in orders:
            side = str(getattr(o.side, "value", o.side)).lower()
            if side != "sell" or o.filled_at is None:
                continue
            pair = to_pair(str(o.symbol))
            if pair not in PAIRS:
                continue
            ts = o.filled_at.timestamp()
            if time.time() - ts < COOLDOWN_SECONDS:
                sell_cooldown[pair] = max(sell_cooldown.get(pair, 0.0), ts)
        active = [f"{p} ({cooldown_remaining(p) / 60:.0f} min left)" for p in sell_cooldown
                  if cooldown_remaining(p) > 0]
        log(f"COOLDOWN: restored from order history: {', '.join(active) or 'none active'}")
    except Exception as e:
        log(f"COOLDOWN: could not read recent order history ({e}); starting with an empty cooldown list.")


def sell_position(pair: str, pos, reason: str) -> bool:
    """Market-sell the whole position and start its re-buy cooldown. Call with trade_lock held."""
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
        sell_cooldown[pair] = time.time()  # blocks re-buying this symbol for 60 minutes
        log(f"SELL {pair} qty={qty} ({reason}) -> order {order.id}. Re-buy cooldown: 60 min.")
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
    """
    Run every 2 seconds with trade_lock held.
      1. Hard stop-loss: sell at -1.8% or worse.
      2. Trailing stop: once profit has reached +1.5%, sell as soon as profit falls 1.2 points
         below the highest profit seen (peak +3.5% -> sell at +2.3%).
    """
    now = time.monotonic()
    for pair in [p for p, t in close_cooldown.items() if t < now and p not in positions]:
        close_cooldown.pop(pair, None)  # position is gone; forget its close-retry timer
    for pair in [p for p in peak_profit if p not in positions]:
        peak_profit.pop(pair, None)     # position closed; next buy starts a fresh peak
        trail_armed.discard(pair)

    for pair, pos in positions.items():
        pnl = position_pnl_pct(pos)
        peak = max(peak_profit.get(pair, pnl), pnl)
        peak_profit[pair] = peak

        if peak >= TRAIL_ACTIVATE_PCT - EPS and pair not in trail_armed:
            trail_armed.add(pair)
            log(f"TRAIL: {pair} trailing stop ARMED (peak {peak * 100:+.2f}%, "
                f"sells if profit drops to {(peak - TRAIL_GAP_PCT) * 100:+.2f}% or lower)")

        if pnl <= -STOP_LOSS_PCT + EPS:
            sell_position(pair, pos, f"STOP-LOSS at {pnl * 100:+.2f}%")
        elif pair in trail_armed and (peak - pnl) >= TRAIL_GAP_PCT - EPS:
            sell_position(pair, pos, f"TRAILING-STOP: peak {peak * 100:+.2f}%, now {pnl * 100:+.2f}%")


# --------------------------------------------------------------------------- #
# Indicators and market scan
# --------------------------------------------------------------------------- #
def compute_sma(close, period: int = SMA_PERIOD):
    if len(close) < period:
        return None
    return float(close.iloc[-period:].mean())


def compute_rsi(close, period: int = RSI_PERIOD):
    """Wilder's RSI on closing prices. Returns None if there is not enough data."""
    delta = close.diff().dropna()
    if len(delta) < period:
        return None
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = float(gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().iloc[-1])
    avg_loss = float(loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().iloc[-1])
    if math.isnan(avg_gain) or math.isnan(avg_loss):
        return None
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def scan_markets() -> list:
    """
    Fetch 15-minute bars (12h, so indicators warm up) and, per pair, compute:
      - 20-period SMA and 14-period RSI
      - % move and relative volume surge over the last 6 hours
      - score = 6h % move * relative volume surge  (directional: rising coins rank highest)
    A pair PASSES the entry filter only if price > SMA20, 45 <= RSI <= 68, and 6h move <= 5%.
    Returns all scanned pairs sorted by score, descending, each with a `passes` flag.
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=INDICATOR_LOOKBACK_HOURS)
    request = CryptoBarsRequest(
        symbol_or_symbols=PAIRS,
        timeframe=TimeFrame(15, TimeFrameUnit.Minute),
        start=start,
        end=end,
    )
    df = crypto_data.get_crypto_bars(request).df
    window_start = end - timedelta(hours=LOOKBACK_HOURS)

    results = []
    for pair in PAIRS:
        try:
            bars = df.xs(pair, level="symbol").sort_index()
        except KeyError:
            log(f"{pair}: no bar data returned, skipping.")
            continue

        close = bars["close"].astype(float)
        sma = compute_sma(close)
        rsi = compute_rsi(close)
        recent = bars[bars.index >= window_start]
        if sma is None or rsi is None or len(recent) < 2:
            log(f"{pair}: not enough bars for SMA/RSI ({len(bars)} bars), skipping.")
            continue

        price = float(close.iloc[-1])
        first_open = float(recent["open"].iloc[0])
        pct_move = (price - first_open) / first_open * 100.0

        if len(recent) >= RECENT_BARS + 2:
            recent_vol = float(recent["volume"].iloc[-RECENT_BARS:].mean())
            base_vol = float(recent["volume"].iloc[:-RECENT_BARS].mean())
            vol_surge = recent_vol / base_vol if base_vol > 0 else 1.0
        else:
            vol_surge = 1.0

        reasons = []
        if price <= sma:
            reasons.append("below SMA20")
        if rsi < RSI_MIN:
            reasons.append(f"RSI<{RSI_MIN:.0f}")
        if rsi > RSI_MAX:
            reasons.append(f"RSI>{RSI_MAX:.0f}")
        if pct_move > MAX_6H_PUMP_PCT:
            reasons.append(f"already pumped >{MAX_6H_PUMP_PCT:.0f}% in {LOOKBACK_HOURS}h")

        results.append({
            "pair": pair,
            "price": price,
            "sma": sma,
            "rsi": rsi,
            "pct_move": pct_move,
            "vol_surge": vol_surge,
            "score": pct_move * vol_surge,
            "passes": not reasons,
            "reject_reason": ", ".join(reasons),
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    for r in results:
        verdict = "PASS" if r["passes"] else f"REJECT ({r['reject_reason']})"
        log(f"SCAN {r['pair']}: price ${r['price']:.6g}, SMA{SMA_PERIOD} ${r['sma']:.6g}, "
            f"RSI {r['rsi']:.1f}, {LOOKBACK_HOURS}h move {r['pct_move']:+.2f}%, "
            f"vol {r['vol_surge']:.2f}x, score {r['score']:.2f} -> {verdict}")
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
            pnl = position_pnl_pct(pos)
            peak = peak_profit.get(pair, pnl)
            holding = (f"HELD (entry ${float(pos.avg_entry_price):.6g}, P&L {pnl * 100:+.2f}%, "
                       f"peak {peak * 100:+.2f}%)")
        else:
            holding = "NOT HELD (passed entry filter)" if info["passes"] else "NOT HELD"
        coin_lines.append(
            f"- {pair}: price ${info['price']:.6g}, SMA{SMA_PERIOD} ${info['sma']:.6g}, "
            f"RSI{RSI_PERIOD} {info['rsi']:.1f}, {LOOKBACK_HOURS}h move {info['pct_move']:+.2f}%, "
            f"volume surge {info['vol_surge']:.2f}x, {holding}"
        )

    open_slots = max(0, MAX_OPEN_POSITIONS - len(positions))
    news_block = "\n".join(f"- {h}" for h in headlines) if headlines else \
        "- (No headlines could be fetched this run; rely on the price/volume data only.)"

    return f"""You are a disciplined crypto trading analyst managing a small paper-trading portfolio.
Strategy: buy only healthy uptrends (price above SMA, RSI 45-68) and avoid chasing exhausted pumps.

Candidate coins (15-minute bar data):
{chr(10).join(coin_lines)}

Portfolio: ${exposure:.2f} of ${PORTFOLIO_CAP:.0f} cap used, {len(positions)} of {MAX_OPEN_POSITIONS} positions open
({open_slots} slot(s) free), max ${MAX_ORDER_USD:.0f} per buy. Exits are automatic: a hard stop at -1.8% and a
trailing stop that arms at +1.5% profit and sells if profit falls 1.2 points below its peak.
If more coins deserve a BUY than there are free slots, only the strongest will be bought, so be selective.

Latest crypto news headlines (your only news source; do not invent news beyond these):
{news_block}

For EACH candidate coin, decide BUY, SELL, or HOLD using the price action, RSI, volume surge,
and any relevant headlines above. Prefer HOLD or SELL if a headline suggests serious negative news
(hack, ban, delisting, lawsuit). Only answer SELL for coins marked HELD.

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

    # Entry candidates: coins that passed the trend/RSI/pump filter, not held, not in cooldown.
    entry_pool = []
    for r in scan:  # already sorted by score, best first
        pair = r["pair"]
        if not r["passes"] or pair in positions:
            continue
        wait = cooldown_remaining(pair)
        if wait > 0:
            log(f"CYCLE: {pair} passed the filter but is in re-buy cooldown ({wait / 60:.0f} min left).")
            continue
        entry_pool.append(pair)

    open_slots = MAX_OPEN_POSITIONS - len(positions)
    entries = entry_pool[:TOP_N] if open_slots > 0 else []
    if open_slots <= 0:
        log(f"CYCLE: {len(positions)}/{MAX_OPEN_POSITIONS} positions open; not looking for new entries.")

    # Held positions always go to Gemini too, so it can recommend a SELL.
    held = [p for p in positions if p in by_pair]
    candidates = entries + held
    log(f"CYCLE: eligible entries: {', '.join(entries) or 'none'}; held: {', '.join(held) or 'none'}")
    if not candidates:
        log("CYCLE: nothing to ask Gemini about this cycle.")
        return

    headlines = fetch_headlines()
    prompt = build_prompt(candidates, by_pair, positions, total_exposure(positions), headlines)
    decisions = ask_gemini_once(prompt, candidates)

    cycle_buys = {}  # {pair: notional} bought this cycle, in case a fill hasn't shown up in positions yet
    for pair in candidates:
        action, reason = decisions[pair]
        log(f"GEMINI {pair}: ACTION: {action} - {reason}")
        ordered = False

        with trade_lock:
            # Re-read positions: the stop loop may have closed something while Gemini was thinking.
            positions = get_positions()
            pos = positions.get(pair)
            open_count = len(set(positions) | set(cycle_buys))
            exposure = total_exposure(positions) + sum(
                n for p, n in cycle_buys.items() if p not in positions)

            if action == "BUY":
                wait = cooldown_remaining(pair)
                if pos is not None or pair in cycle_buys:
                    log(f"{pair}: BUY skipped, already holding it.")
                elif wait > 0:
                    log(f"{pair}: BUY skipped, re-buy cooldown ({wait / 60:.0f} min left).")
                elif open_count >= MAX_OPEN_POSITIONS:
                    log(f"{pair}: BUY skipped, already at {MAX_OPEN_POSITIONS} open positions.")
                else:
                    cash = float(trading.get_account().cash)
                    notional = min(MAX_ORDER_USD, PORTFOLIO_CAP - exposure, cash)
                    if notional < MIN_ORDER_NOTIONAL:
                        log(f"{pair}: BUY skipped, portfolio cap or cash exhausted "
                            f"(exposure ${exposure:.2f}/${PORTFOLIO_CAP:.0f}).")
                    elif buy_notional(pair, notional, reason):
                        cycle_buys[pair] = notional
                        ordered = True
            elif action == "SELL":
                if pos is None:
                    log(f"{pair}: SELL ignored, no position held.")
                else:
                    ordered = sell_position(pair, pos, reason)

        if ordered:
            time.sleep(2)  # let the fill register before the next coin's checks

    with trade_lock:
        final_positions = get_positions()
    log(f"CYCLE: done. Exposure ${total_exposure(final_positions):.2f} / ${PORTFOLIO_CAP:.0f}, "
        f"{len(final_positions)}/{MAX_OPEN_POSITIONS} positions: {', '.join(final_positions) or 'none'}")


def safe_run_cycle() -> None:
    try:
        run_cycle()
    except Exception as e:
        log(f"CYCLE: unexpected error: {e}\n{traceback.format_exc()}")


# --------------------------------------------------------------------------- #
# Hand off to the next GitHub Actions run
# --------------------------------------------------------------------------- #
def dispatch_next_run() -> bool:
    """
    POST to the GitHub REST API to start the next run of bot.yml (workflow_dispatch).
    The workflow's concurrency rule queues it until this job finishes, so the handoff is seamless.
    Returns True if GitHub accepted the request.
    """
    if not GITHUB_TOKEN or not GITHUB_REPOSITORY:
        log("NEXT RUN: GITHUB_TOKEN or GITHUB_REPOSITORY not set; skipping dispatch "
            "(the hourly cron will start the next run).")
        return False

    url = f"https://api.github.com/repos/{GITHUB_REPOSITORY}/actions/workflows/{WORKFLOW_FILE}/dispatches"
    body = json.dumps({"ref": DISPATCH_REF}).encode("utf-8")

    for attempt in range(1, DISPATCH_ATTEMPTS + 1):
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + GITHUB_TOKEN,
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
                "User-Agent": "crypto-paper-bot",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                status = resp.status
            if status in (200, 201, 204):  # GitHub returns 204 No Content on success
                log(f"NEXT RUN: dispatched {WORKFLOW_FILE} on '{DISPATCH_REF}' in {GITHUB_REPOSITORY} "
                    f"(HTTP {status}); it will start as soon as this job finishes.")
                return True
            log(f"NEXT RUN: unexpected HTTP {status} from GitHub (attempt {attempt}).")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            log(f"NEXT RUN: GitHub rejected the dispatch with HTTP {e.code} (attempt {attempt}): {detail}")
            if e.code < 500:
                break  # 401/403/404/422 won't fix themselves on retry (check token permissions / ref / path)
        except Exception as e:
            log(f"NEXT RUN: dispatch request failed (attempt {attempt}): {e}")
        if attempt < DISPATCH_ATTEMPTS:
            time.sleep(3 * attempt)

    log("NEXT RUN: dispatch FAILED; the hourly cron trigger will start the next run instead.")
    return False


# --------------------------------------------------------------------------- #
# Main: 2-second position watchdog + 15-minute scheduler, for up to MAX_RUNTIME seconds
# --------------------------------------------------------------------------- #
def handle_signal(signum, frame) -> None:
    log(f"Received signal {signum}; shutting down cleanly.")
    stop_event.set()


def describe_positions(positions: dict) -> str:
    if not positions:
        return "none"
    parts = []
    for pair, pos in positions.items():
        pnl = position_pnl_pct(pos)
        peak = peak_profit.get(pair, pnl)
        trail = ", trail ON" if pair in trail_armed else ""
        parts.append(f"{pair} {pnl * 100:+.2f}% (peak {peak * 100:+.2f}%{trail})")
    return "; ".join(parts)


def main() -> None:
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    start_time = time.monotonic()  # recorded at launch; the 5-hour limit is measured from here
    started_at = datetime.now(timezone.utc)
    ends_at = started_at + timedelta(seconds=MAX_RUNTIME)
    log(f"Bot starting (Alpaca PAPER trading). Will run for {MAX_RUNTIME}s "
        f"({MAX_RUNTIME / 3600:.1f}h) until about {ends_at.strftime('%Y-%m-%d %H:%M:%S')} UTC.")
    log(f"Gemini model order: {', '.join(GEMINI_MODELS)}")
    log(f"Strategy: entry needs price>SMA{SMA_PERIOD}, RSI{RSI_PERIOD} {RSI_MIN:.0f}-{RSI_MAX:.0f}, "
        f"6h move<={MAX_6H_PUMP_PCT:.0f}%; max {MAX_OPEN_POSITIONS} positions, ${MAX_ORDER_USD:.0f}/buy; "
        f"stop -{STOP_LOSS_PCT * 100:.1f}%, trail arms +{TRAIL_ACTIVATE_PCT * 100:.1f}% "
        f"with {TRAIL_GAP_PCT * 100:.1f}-pt gap; {COOLDOWN_SECONDS // 60} min re-buy cooldown")

    scan_thread = None
    exit_reason = "limit"  # "limit" = ran the full time, "signal" = cancelled/terminated, "error" = crashed

    try:
        try:
            account = trading.get_account()
            log(f"Connected to Alpaca PAPER account. Equity ${float(account.equity):.2f}, "
                f"cash ${float(account.cash):.2f}")
        except Exception as e:
            log(f"Could not read Alpaca account at startup (will keep retrying in the loop): {e}")

        with trade_lock:
            seed_cooldowns_from_history()

        next_scan = time.monotonic()  # first scan runs immediately
        next_heartbeat = time.monotonic() + HEARTBEAT_INTERVAL
        consecutive_errors = 0

        while True:
            loop_start = time.monotonic()
            elapsed = loop_start - start_time
            if stop_event.is_set():
                exit_reason = "signal"
                break
            if elapsed >= MAX_RUNTIME:
                log(f"Reached the {MAX_RUNTIME}s run limit.")
                break
            remaining = MAX_RUNTIME - elapsed

            try:
                with trade_lock:
                    positions = get_positions()
                    check_stops(positions)
                consecutive_errors = 0

                if loop_start >= next_heartbeat:
                    log(f"HEARTBEAT: {len(positions)}/{MAX_OPEN_POSITIONS} position(s): "
                        f"{describe_positions(positions)} | exposure ${total_exposure(positions):.2f} "
                        f"/ ${PORTFOLIO_CAP:.0f} | {remaining / 60:.0f} min of runtime left")
                    next_heartbeat = loop_start + HEARTBEAT_INTERVAL

                if loop_start >= next_scan:
                    if scan_thread is not None and scan_thread.is_alive():
                        log("CYCLE: previous cycle still running, skipping this slot.")
                        next_scan = loop_start + SCAN_INTERVAL
                    elif remaining < MIN_TIME_FOR_NEW_CYCLE:
                        log("CYCLE: too close to the run limit; the next job will scan at startup.")
                        next_scan = float("inf")
                    else:
                        scan_thread = threading.Thread(target=safe_run_cycle, name="scan-cycle", daemon=True)
                        scan_thread.start()
                        next_scan = loop_start + SCAN_INTERVAL

            except Exception as e:
                consecutive_errors += 1
                log(f"WATCHDOG: error checking positions ({consecutive_errors} in a row): {e}")

            if consecutive_errors:
                delay = min(POSITION_CHECK_INTERVAL * (consecutive_errors + 1), 30)  # back off on API trouble
            else:
                delay = max(0.0, POSITION_CHECK_INTERVAL - (time.monotonic() - loop_start))
            stop_event.wait(delay)  # like sleep, but wakes immediately on SIGTERM/SIGINT

    except Exception:
        exit_reason = "error"
        log(f"FATAL: unexpected error in main loop:\n{traceback.format_exc()}")
        raise  # the finally block below still runs, then the job is marked failed

    finally:
        # ---- Clean shutdown. Each step is guarded so the hand-off below always gets its turn. ----
        try:
            if scan_thread is not None and scan_thread.is_alive():
                log(f"Waiting up to {SHUTDOWN_JOIN_TIMEOUT}s for the in-flight cycle to finish...")
                scan_thread.join(timeout=SHUTDOWN_JOIN_TIMEOUT)
        except Exception as e:
            log(f"Shutdown: error while waiting for the scan cycle: {e}")
        try:
            with trade_lock:
                final_positions = get_positions()
            log(f"Exiting ({exit_reason}). Open positions are left in place for the next job: "
                f"{', '.join(final_positions) or 'none'} "
                f"(exposure ${total_exposure(final_positions):.2f} / ${PORTFOLIO_CAP:.0f})")
        except Exception as e:
            log(f"Exiting ({exit_reason}); could not read final positions: {e}")

        # ---- Hand off: trigger the next workflow run right before exiting ----
        ran_for = time.monotonic() - start_time
        if exit_reason == "signal":
            log("NEXT RUN: not dispatching because this job was cancelled/terminated "
                "(so cancelling the workflow really stops the bot).")
        elif exit_reason == "error" and ran_for < MIN_RUNTIME_FOR_ERROR_DISPATCH:
            log(f"NEXT RUN: not dispatching because the bot crashed after only {ran_for:.0f}s "
                f"(avoids a crash loop; the hourly cron will retry).")
        else:
            dispatch_next_run()


if __name__ == "__main__":
    main()
