# main.py - Phase 4.2 (alerts only) with timeframe + short reason in alerts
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

POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", 1800))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# init OpenAI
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
                txt = await r.text()
                print(f"[WARN] HTTP {r.status} for {url} -> {txt[:200]}")
                return None
            return await r.json()
    except Exception as e:
        print(f"[WARN] fetch_json exception for {url}: {e}")
        return None

async def fetch_data(session: aiohttp.ClientSession, symbol: str):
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

# ----------------- OpenAI analysis (internal) -----------------
async def analyze_openai(market_map: dict) -> str | None:
    """
    Prompt asks GPT to output lines in structured form:
    SYMBOL - BIAS - TIMEFRAMES - REASON
    Example:
    BTCUSDT - BUY - 30m,1h - ascending triangle breakout with rising volume
    """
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
            "You are a concise crypto technical analyst. For each symbol, read the price, volume, open interest and last 10 candles "
            "(30m, 1h, 4h). Identify major chart patterns and candlestick signals. For each symbol output ONE LINE in the EXACT format:\n\n"
            "SYMBOL - BIAS - TIMEFRAMES - REASON\n\n"
            "Where:\n"
            "- SYMBOL is e.g. BTCUSDT\n"
            "- BIAS is one of BUY / SELL / NEUTRAL (single word)\n"
            "- TIMEFRAMES is a comma-separated subset of 30m,1h,4h where the pattern/confirmation appears (use '30m' '1h' '4h')\n"
            "- REASON is a short 8-12 word explanation (why BUY/SELL), mention pattern or volume/OI context.\n\n"
            "Example:\n"
            "BTCUSDT - BUY - 30m,1h - ascending triangle breakout with rising volume\n\n"
            "Now analyze the following data and output one line per symbol exactly as specified (no extra commentary):\n\n"
            + "\n".join(parts)
        )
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
        # log full analysis in server logs (not sent to Telegram)
        print("=== OpenAI structured analysis ===")
        print(text[:4000])
        print("==================================")
        return text
    except Exception as e:
        print("[ERROR] OpenAI analyze failed:", e)
        return None

# ----------------- Parse structured OpenAI output -----------------
def parse_structured_analysis(text: str) -> dict:
    """
    Parse lines like:
    BTCUSDT - BUY - 30m,1h - ascending triangle breakout with rising volume
    Returns dict: {symbol: {"bias":"BUY","tfs":"30m,1h","reason":"..."}}
    """
    out = {}
    if not text:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line: continue
        # try to split by ' - ' into 4 parts
        parts = [p.strip() for p in line.split(" - ")]
        if len(parts) >= 3:
            sym = parts[0].upper()
            bias = parts[1].upper() if len(parts) > 1 else "NEUTRAL"
            tfs = parts[2] if len(parts) > 2 else ""
            reason = parts[3] if len(parts) > 3 else ""
            # If reason missing but there is extra after 3rd split, join
            if len(parts) > 4:
                reason = " - ".join(parts[3:])
            out[sym] = {"bias": bias, "tfs": tfs, "reason": reason}
        else:
            # fallback: try to find symbol and bias keywords
            up = line.upper()
            for sym in SYMBOLS:
                if sym in up:
                    b = "NEUTRAL"
                    if "BUY" in up: b = "BUY"
                    elif "SELL" in up: b = "SELL"
                    # attempt to extract tiny reason (after hyphen)
                    reason = ""
                    m = line.split("-", 2)
                    if len(m) == 3:
                        reason = m[2].strip()
                    out[sym] = {"bias": b, "tfs": "", "reason": reason}
    return out

# ----------------- Risk detection -----------------
def detect_risk(prev: dict, curr: dict) -> list:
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
        await send_telegram(session, "*Bot online — Phase 4.2 (alerts only)*")
        last_bias_hist = {s: [] for s in SYMBOLS}
        prev_market_map = {}

        while True:
            start_ts = time.time()
            # fetch all data concurrently
            tasks = [fetch_data(session, s) for s in SYMBOLS]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            market_map = {}
            for i, s in enumerate(SYMBOLS):
                r = results[i]
                if isinstance(r, Exception) or r is None:
                    print(f"[WARN] fetch failed for {s}: {r}")
                    market_map[s] = {}
                else:
                    market_map[s] = r

            # analysis (structured)
            analysis_text = await analyze_openai(market_map)
            parsed = parse_structured_analysis(analysis_text) if analysis_text else {}

            # Immediate alerts and strong confirmations
            for sym, info in parsed.items():
                bias = info.get("bias", "NEUTRAL")
                tfs = info.get("tfs", "")
                reason = info.get("reason", "")
                if bias in ("BUY", "SELL"):
                    # Immediate alert with timeframe and short reason
                    tf_part = f" · TF: {tfs}" if tfs else ""
                    reason_part = f" · Reason: {reason}" if reason else ""
                    await send_telegram(session, f"🚨 ALERT: {sym} → {bias}{tf_part}{reason_part}")

                # update history and check strong signal (3 confirmations)
                hist = last_bias_hist.get(sym, [])
                hist.append(bias)
                if len(hist) > 3:
                    hist.pop(0)
                last_bias_hist[sym] = hist
                if len(hist) == 3 and all(h == bias for h in hist) and bias in ("BUY", "SELL"):
                    # send strong signal (include last reason/timeframe)
                    tf_part = f" · TF: {tfs}" if tfs else ""
                    reason_part = f" · Reason: {reason}" if reason else ""
                    await send_telegram(session, f"🔥 STRONG {bias} Signal: {sym} (3 confirmations){tf_part}{reason_part}")

            # Risk alerts (compare prev and curr)
            for sym in SYMBOLS:
                prev = prev_market_map.get(sym)
                curr = market_map.get(sym)
                r_alerts = detect_risk(prev, curr)
                for a in r_alerts:
                    await send_telegram(session, f"{a} on {sym}")

            prev_market_map = market_map

            # debug log
            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now}] cycle complete. Parsed signals: {parsed}")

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
