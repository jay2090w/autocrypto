"""
bot.py - Crypto paper trading bot for GitHub Actions.

- Alpaca paper trading via alpaca-py
- Gemini 2.5 Flash (google-genai) with Google Search grounding for decisions
- Risk rules: $1,000 virtual portfolio cap, $100 max per buy, 2% stop-loss, 4% take-profit

Required environment variables: ALPACA_KEY, ALPACA_SECRET, GEMINI_KEY
Dependencies: pip install alpaca-py google-genai pandas
"""

import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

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
# gemini-2.5-flash is no longer available to new API users; 3.5 Flash-Lite is the
# suggested replacement and supports Google Search grounding. Override with the
# optional GEMINI_MODEL env var (e.g. "gemini-3.5-flash") without editing code.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# --------------------------------------------------------------------------- #
# Clients
# --------------------------------------------------------------------------- #
trading = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=True)
crypto_data = CryptoHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
gemini = genai.Client(api_key=GEMINI_KEY)


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def to_pair(symbol: str) -> str:
    """Normalize 'BTCUSD' or 'BTC/USD' to 'BTC/USD'."""
    if "/" in symbol:
        return symbol
    if symbol.endswith("USD"):
        return f"{symbol[:-3]}/USD"
    return symbol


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
    qty = float(getattr(pos, "qty_available", None) or pos.qty)
    if qty <= 0:
        log(f"{pair}: nothing available to sell.")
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
        log(f"SELL {pair} qty={qty} ({reason}) -> order {order.id}")
        return True
    except Exception as e:
        log(f"SELL failed for {pair}: {e}")
        return False


def buy_notional(pair: str, notional: float, reason: str) -> bool:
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


def enforce_stops(positions: dict) -> set:
    """Sell any position hitting stop-loss or take-profit. Returns pairs sold."""
    sold = set()
    for pair, pos in positions.items():
        pnl = position_pnl_pct(pos)
        log(f"{pair}: holding, P&L {pnl * 100:+.2f}%")
        if pnl <= -STOP_LOSS_PCT:
            if sell_position(pair, pos, f"stop-loss at {pnl * 100:+.2f}%"):
                sold.add(pair)
        elif pnl >= TAKE_PROFIT_PCT:
            if sell_position(pair, pos, f"take-profit at {pnl * 100:+.2f}%"):
                sold.add(pair)
    return sold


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
# Gemini decision (Google Search grounding, plain-text output)
# --------------------------------------------------------------------------- #
ACTION_RE = re.compile(r"^\s*\**\s*ACTION:\s*(BUY|SELL|HOLD)\b\s*[-:\u2013\u2014]?\s*(.*)$",
                       re.IGNORECASE | re.MULTILINE)


def ask_gemini(info: dict, pos, exposure: float) -> tuple:
    """Returns (action, reason). Defaults to HOLD on any failure."""
    coin = info["pair"].split("/")[0]
    if pos is not None:
        holding = (f"We currently HOLD {coin}: entry ${float(pos.avg_entry_price):.6g}, "
                   f"current P&L {position_pnl_pct(pos) * 100:+.2f}%.")
    else:
        holding = f"We do NOT currently hold {coin}."

    prompt = f"""You are a disciplined crypto trading analyst managing a small paper-trading portfolio.

Coin: {info['pair']}
Latest price: ${info['price']:.6g}
Price move over last {LOOKBACK_HOURS}h (15-min bars): {info['pct_move']:+.2f}%
Relative volume surge (last hour vs prior): {info['vol_surge']:.2f}x
{holding}
Portfolio exposure: ${exposure:.2f} of ${PORTFOLIO_CAP:.0f} cap.
Risk rules are handled elsewhere (2% stop-loss, 4% take-profit).

Use Google Search to check the latest news and catalysts for {coin} right now
(regulation, ETF flows, hacks, listings, upgrades, partnerships, macro events).
Then decide whether to BUY, SELL, or HOLD. Only answer SELL if we hold the coin.

Respond with EXACTLY one line and nothing else, in this format:
ACTION: BUY - short reason
or
ACTION: SELL - short reason
or
ACTION: HOLD - short reason
Keep the reason under 25 words."""

    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        temperature=0.2,
    )

    for attempt in range(1, 4):
        try:
            response = gemini.models.generate_content(
                model=GEMINI_MODEL, contents=prompt, config=config
            )
            text = (response.text or "").strip()
            match = ACTION_RE.search(text)
            if match:
                action = match.group(1).upper()
                reason = match.group(2).strip() or "no reason given"
                return action, reason
            log(f"{info['pair']}: unparseable Gemini reply (attempt {attempt}): {text[:200]!r}")
        except Exception as e:
            log(f"{info['pair']}: Gemini error (attempt {attempt}): {e}")
        time.sleep(3 * attempt)

    return "HOLD", "Gemini unavailable or unparseable; defaulting to HOLD"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    account = trading.get_account()
    log(f"Connected to Alpaca PAPER account. Equity ${float(account.equity):.2f}, "
        f"cash ${float(account.cash):.2f}")

    # 1) Enforce stop-loss / take-profit on existing positions first.
    positions = get_positions()
    sold_now = enforce_stops(positions)
    if sold_now:
        time.sleep(2)  # let fills settle before re-reading positions
        positions = get_positions()

    # 2) Scan the market and pick the top movers.
    scan = scan_markets()
    if not scan:
        log("No market data available. Exiting.")
        return
    by_pair = {r["pair"]: r for r in scan}

    candidates = [r["pair"] for r in scan[:TOP_N]]
    for pair in positions:  # always include currently held positions
        if pair not in candidates and pair in by_pair:
            candidates.append(pair)
    candidates = [p for p in candidates if p not in sold_now]
    log(f"Candidates sent to Gemini: {', '.join(candidates) if candidates else 'none'}")

    # 3) Ask Gemini about each candidate and act on the decision.
    for pair in candidates:
        exposure = total_exposure(positions)
        pos = positions.get(pair)
        action, reason = ask_gemini(by_pair[pair], pos, exposure)
        log(f"GEMINI {pair}: ACTION: {action} - {reason}")

        if action == "BUY":
            remaining_cap = PORTFOLIO_CAP - exposure
            cash = float(trading.get_account().cash)
            notional = min(MAX_BUY_ORDER, remaining_cap, cash)
            if notional < MIN_ORDER_NOTIONAL:
                log(f"{pair}: BUY skipped, portfolio cap or cash exhausted "
                    f"(exposure ${exposure:.2f}/${PORTFOLIO_CAP:.0f}).")
                continue
            if buy_notional(pair, notional, reason):
                time.sleep(2)
                positions = get_positions()

        elif action == "SELL":
            if pos is None:
                log(f"{pair}: SELL ignored, no position held.")
                continue
            if sell_position(pair, pos, reason):
                time.sleep(2)
                positions = get_positions()

        # HOLD: nothing to do.

        time.sleep(1)  # be gentle with API rate limits

    final_positions = get_positions()
    log(f"Done. Exposure ${total_exposure(final_positions):.2f} / ${PORTFOLIO_CAP:.0f}, "
        f"open positions: {', '.join(final_positions) or 'none'}")


if __name__ == "__main__":
    main()
