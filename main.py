# main.py - Phase 4.2 (final) - GPT internal analysis, Alerts only to Telegram
import os
import asyncio
import aiohttp
import time
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ----------------- Config -----------------
SYMBOLS = [
    "BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","AAVEUSDT",
    "TRXUSDT","DOGEUSDT","BNBUSDT","ADAUSDT","LTCUSDT","LINKUSDT"
]

# Poll interval in seconds (30 minutes default)
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", 1800))

# Telegram / OpenAI env
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Initialize OpenAI client if key present
client = None
if OPENAI_API_KEY:
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
    except Exception as e:
        print("[WARN] OpenAI init failed:", e)
        client = None
else:
    print("[WARN] OPENAI_API_KEY not set. Analysis disabled.")

# ----------------- Endpoints -----------------
TICKER_URL = "https://api.binance.com/api/v3/ticker/24hr?symbol={symbol}"
CANDLE_URL = "https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit=50"
OI_URL = "https://fapi.binance.com/fapi/v1/openInterest?symbol={symbol}"
LONGSHORT_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={symbol}&period=30m&limit=1"

# ----------------- Helpers -----------------
async def send_telegram(session: aiohttp.ClientSession, text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ERROR] Telegram credentials missing; cannot send message.")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}
    try:
        async with session.post(url, json=payload, timeout=15) as resp:
            txt = await resp.text()
            if resp.status != 200:
                print(f"[ERROR] Telegram send failed {resp.status}: {txt}")
                return False
            return True
    except Exception as e:
        print("[ERROR] Telegram send exception:", e)
        return False

async def fetch_json(session: aiohttp.ClientSession, url: str):
    try:
        async with session.get(url, timeout=15) as r:
            if r.status != 200:
                # print debug
                txt = await r.text()
                print(f"[WARN] HTTP {r.status} for {url} -> {txt[:200]}")
                return None
            return await r.json()
    except Exception as e:
        print(f"[WARN] fetch_json exception for {url}: {e}")
        return None

async def fetch_data(session: aiohttp.ClientSession, symbol: str):
    # fetch ticker, candles for 30m,1h,4h, OI, long/short ratio
    ticker = await fetch_json(session, TICKER_URL.format(symbol=symbol))
    candles_30m = await fetch_json(session, CANDLE_URL.format(symbol=symbol, interval="30m"))
    candles_1h  = await fetch_json(session, CANDLE_URL.format(symbol=symbol, interval="1h"))
    candles_4h  = await fetch_json(session, CANDLE_URL.format(symbol=symbol, interval="4h"))
    oi = await fetch_json(session, OI_URL.format(symbol=symbol))
    ls = await fetch_json(session, LONGSHORT_URL.format(symbol=symbol))
    out = {}
    if ticker:
        try:
            out["price"] = float(ticker.get("lastPrice", 0))
            out["volume"] = float(ticker.get("volume", 0))
        except:
            out["price"] = None
            out["volume"] = None
    if candles_30m and isinstance(candles_30m, list):
        out["candles_30m"] = [[float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in candles_30m]
    if candles_1h and isinstance(candles_1h, list):
        out["candles_1h"] = [[float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in candles_1h]
    if candles_4h and isinstance(candles_4h, list):
        out["candles_4h"] = [[float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in candles_4h]
    if oi and isinstance(oi, dict):
        try:
            out["oi"] = float(oi.get("openInterest", 0))
        except:
            out["oi"] = None
    if ls and isinstance(ls, list) and ls:
        try:
            out["long_short_ratio"] = float(ls[0].get("longShortRatio", 1))
        except:
            out["long_short_ratio"] = None
    return out

# ----------------- OpenAI analysis (internal only) -----------------
async def analyze_openai(market_map: dict) -> str | None:
    if not client:
        return None
    try:
        parts = []
        for s in SYMBOLS:
            d = market_map.get(s) or {}
            parts.append(f"{s}: price={d.get('price','NA')} vol={d.get('volume','NA')} oi={d.get('oi','NA')} ls={d.get('long_short_ratio','NA')}")
            for tf in ("candles_30m","candles_1h","candles_4h"):
                if d.get(tf):
                    last10 = d[tf][-10:]
                    ct = ",".join([f"[{c[0]},{c[1]},{c[2]},{c[3]}]" for c in last10])
                    parts.append(f"{s} {tf} last10: {ct}")
        prompt = (
            "You are a concise crypto technical analyst. For each symbol provided, read the price, volume, open interest and last 10 candles "
            "(30m, 1h, 4h). Identify common chart patterns (triangle, flag, double top/bottom, head and shoulders), candlestick signals "
            "(hammer, engulfing, doji), and give a final one-word bias BUY, SELL or NEUTRAL with a one-line reasoning. Output should include the symbol code "
            "followed by bias and a short reason. Example line: 'BTCUSDT - BUY - ascending triangle breakout likely'.\n\n"
            + "\n".join(parts)
        )
        # call OpenAI in thread to avoid blocking event loop
        resp = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=700,
                temperature=0.15,
            ),
        )
        text = resp.choices[0].message.content.strip()
        # print full analysis into logs for debugging (not sent to Telegram)
        print("=== OpenAI analysis ===")
        print(text[:4000])  # cap large outputs in logs
        print("=======================")
        return text
    except Exception as e:
        print("[ERROR] OpenAI analyze failed:", e)
        return None

# ----------------- Bias extraction -----------------
def extract_bias(analysis_text: str) -> dict:
    """
    Return dict {symbol: bias} where bias in {"BUY","SELL","NEUTRAL"}.
    Looks for lines containing symbol and BUY/SELL/NEUTRAL keywords.
    """
    out = {}
    if not analysis_text:
        return out
    lines = [ln.strip() for ln in analysis_text.splitlines() if ln.strip()]
    for ln in lines:
        up = ln.upper()
        for sym in SYMBOLS:
            if sym in up:
                if "BUY" in up:
                    out[sym] = "BUY"
                elif "SELL" in up:
                    out[sym] = "SELL"
                elif "NEUTRAL" in up:
                    out[sym] = "NEUTRAL"
    return out

# ----------------- Risk detection -----------------
def detect_risk(prev: dict, curr: dict) -> list:
    """
    Compare prev and curr dict for a single symbol.
    Return list of alert strings (empty if none).
    """
    alerts = []
    if not prev or not curr:
        return alerts
    try:
        pv = prev.get("volume")
        cv = curr.get("volume")
        if pv and cv and cv > 1.2 * pv:
            alerts.append("⚠️ Volume spike >20%")
    except Exception:
        pass
    try:
        poi = prev.get("oi")
        coi = curr.get("oi")
        if poi and coi and coi > 1.2 * poi:
            alerts.append("⚠️ OI Jump >20%")
    except Exception:
        pass
    return alerts

# ----------------- Main loop -----------------
async def task_loop():
    async with aiohttp.ClientSession() as session:
        # startup ping
        await send_telegram(session, "*Bot online — Phase 4.2 (alerts only)*")
        last_bias_hist = {s: [] for s in SYMBOLS}   # maintain last N biases per symbol
        prev_market_map = {}                       # keep previous snapshot for risk checks

        while True:
            start_ts = time.time()
            market_map = {}
            # fetch data concurrently
            tasks = [fetch_data(session, s) for s in SYMBOLS]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for i, s in enumerate(SYMBOLS):
                res = results[i]
                if isinstance(res, Exception) or res is None:
                    print(f"[WARN] fetch failed for {s}: {res}")
                    market_map[s] = {}
                else:
                    market_map[s] = res

            # run OpenAI analysis (internal)
            analysis = await analyze_openai(market_map)

            # extract biases from analysis
            biases = extract_bias(analysis) if analysis else {}

            # ALERTS: Immediate BUY/SELL and Strong signals
            for sym, bias in biases.items():
                # immediate alert for BUY/SELL
                if bias in ("BUY", "SELL"):
                    await send_telegram(session, f"🚨 ALERT: {sym} → {bias}")

                # update bias history and check for 3 confirmations
                hist = last_bias_hist.get(sym, [])
                hist.append(bias)
                # keep only last 3
                if len(hist) > 3:
                    hist.pop(0)
                last_bias_hist[sym] = hist
                if len(hist) == 3 and all(h == bias for h in hist) and bias in ("BUY", "SELL"):
                    await send_telegram(session, f"🔥 STRONG {bias} Signal: {sym} (3 confirmations)")

            # RISK ALERTS: compare prev and current
            for sym in SYMBOLS:
                prev = prev_market_map.get(sym)
                curr = market_map.get(sym)
                r_alerts = detect_risk(prev, curr)
                for a in r_alerts:
                    await send_telegram(session, f"{a} on {sym}")

            # rotate prev snapshot
            prev_market_map = market_map

            # DEBUG: print summary to logs
            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now}] Cycle done. Fetched {len(SYMBOLS)} symbols. Analysis biases: {biases}")

            # sleep until next cycle, accounting for elapsed time
            elapsed = time.time() - start_ts
            to_sleep = max(0, POLL_INTERVAL - elapsed)
            await asyncio.sleep(to_sleep)

# ----------------- Entrypoint -----------------
def main():
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ERROR] TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set in .env")
        return
    print("[INFO] Starting Phase 4.2 bot (alerts only). Poll interval:", POLL_INTERVAL)
    try:
        asyncio.run(task_loop())
    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")

if __name__ == "__main__":
    main()
