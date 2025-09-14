# main.py - Phase 4.1 Binance Pro Bot (Alerts + Strong Signals + Risk Alerts)
import os, asyncio, aiohttp
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Config
SYMBOLS = [
    "BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","AAVEUSDT",
    "TRXUSDT","DOGEUSDT","BNBUSDT","ADAUSDT","LTCUSDT","LINKUSDT"
]
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", 1800))  # 30 mins
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL","gpt-4o-mini")

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Binance endpoints
TICKER_URL = "https://api.binance.com/api/v3/ticker/24hr?symbol={symbol}"
CANDLE_URL = "https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit=50"
OI_URL = "https://fapi.binance.com/fapi/v1/openInterest?symbol={symbol}"
LONGSHORT_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={symbol}&period=30m&limit=1"

# Telegram send
async def send_telegram(session, text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ERROR] Telegram vars missing")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode":"Markdown"}
    async with session.post(url,json=payload) as resp:
        if resp.status != 200:
            print("[ERROR] Telegram send failed", await resp.text())

# Fetch helpers
async def fetch_json(session,url):
    try:
        async with session.get(url, timeout=15) as r:
            if r.status != 200:
                return None
            return await r.json()
    except:
        return None

async def fetch_data(session,symbol):
    ticker = await fetch_json(session,TICKER_URL.format(symbol=symbol))
    candles_30m = await fetch_json(session,CANDLE_URL.format(symbol=symbol,interval="30m"))
    candles_1h = await fetch_json(session,CANDLE_URL.format(symbol=symbol,interval="1h"))
    candles_4h = await fetch_json(session,CANDLE_URL.format(symbol=symbol,interval="4h"))
    oi = await fetch_json(session,OI_URL.format(symbol=symbol))
    ls = await fetch_json(session,LONGSHORT_URL.format(symbol=symbol))
    d={}
    if ticker:
        d["price"]=float(ticker.get("lastPrice",0))
        d["volume"]=float(ticker.get("volume",0))
    if candles_30m: d["candles_30m"]=[[float(x[1]),float(x[2]),float(x[3]),float(x[4])] for x in candles_30m]
    if candles_1h: d["candles_1h"]=[[float(x[1]),float(x[2]),float(x[3]),float(x[4])] for x in candles_1h]
    if candles_4h: d["candles_4h"]=[[float(x[1]),float(x[2]),float(x[3]),float(x[4])] for x in candles_4h]
    if oi: d["oi"]=float(oi.get("openInterest",0))
    if ls and isinstance(ls,list) and ls:
        ratio=float(ls[0].get("longShortRatio",1))
        d["long_short_ratio"]=ratio
    return d

# OpenAI analysis
async def analyze_openai(market_map):
    if not client: return None
    try:
        lines=[]
        for s,d in market_map.items():
            if not d: continue
            lines.append(f"{s}: Price={d.get('price')} Vol={d.get('volume')} OI={d.get('oi')} L/S={d.get('long_short_ratio','NA')}")
            for tf in ["candles_30m","candles_1h","candles_4h"]:
                if d.get(tf):
                    c=d[tf][-10:]
                    ctext=[f"[{o},{h},{l},{c}]" for o,h,l,c in c]
                    lines.append(f"{s} {tf}: " + ", ".join(ctext))
        prompt="You are a crypto analyst. For each symbol, analyze the candles (30m,1h,4h), OI and long/short ratio. Identify patterns (triangle, double top/bottom, H&S), give candlestick signals and final BUY/SELL/NEUTRAL bias."
        prompt+="\n"+"\n".join(lines)
        resp=await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role":"user","content":prompt}],
                max_tokens=800,temperature=0.2
            )
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print("[ERROR] OpenAI",e)
        return None

# --- Bias Extraction ---
def extract_bias(analysis_text):
    results={}
    if not analysis_text: return results
    for line in analysis_text.splitlines():
        for sym in SYMBOLS:
            if sym in line.upper():
                if "BUY" in line.upper():
                    results[sym]="BUY"
                elif "SELL" in line.upper():
                    results[sym]="SELL"
                elif "NEUTRAL" in line.upper():
                    results[sym]="NEUTRAL"
    return results

# --- Risk Alerts ---
def detect_risk(prev_data, curr_data):
    alerts=[]
    if not prev_data or not curr_data: return alerts
    try:
        if prev_data.get("volume") and curr_data.get("volume"):
            if curr_data["volume"]>1.2*prev_data["volume"]:
                alerts.append("⚠️ Volume spike >20%")
        if prev_data.get("oi") and curr_data.get("oi"):
            if curr_data["oi"]>1.2*prev_data["oi"]:
                alerts.append("⚠️ OI Jump >20%")
    except: pass
    return alerts

# Main loop
async def task_loop():
    async with aiohttp.ClientSession() as session:
        await send_telegram(session,"*Bot online — Phase 4.1 Binance Pro*")
        last_bias_hist={s:[] for s in SYMBOLS}
        prev_market_map={}
        while True:
            market_map={}
            for s in SYMBOLS:
                market_map[s]=await fetch_data(session,s)
            analysis=await analyze_openai(market_map)

            # Snapshot message
            header=[f"*{s}*: {d.get('price')} (Vol={d.get('volume')}, OI={d.get('oi')}, L/S={d.get('long_short_ratio','NA')})" for s,d in market_map.items() if d]
            msg=f"*Snapshot (UTC {datetime.utcnow().strftime('%H:%M')})*\n" + "\n".join(header)
            if analysis: msg+="\n\n🧠 Analysis:\n"+analysis[:1500]
            await send_telegram(session,msg)

            # --- Alerts ---
            if analysis:
                biases=extract_bias(analysis)
                for sym,bias in biases.items():
                    # Highlighted BUY/SELL
                    if bias in ["BUY","SELL"]:
                        await send_telegram(session,f"🚨 ALERT: {sym} → {bias}")

                    # Strong signal detection
                    last_bias_hist[sym].append(bias)
                    if len(last_bias_hist[sym])>3:
                        last_bias_hist[sym].pop(0)
                    if len(last_bias_hist[sym])==3 and all(b==bias for b in last_bias_hist[sym]):
                        await send_telegram(session,f"🔥 STRONG {bias} Signal: {sym} (3 confirmations)")

            # Risk Alerts
            for sym,d in market_map.items():
                alerts=detect_risk(prev_market_map.get(sym),d)
                for a in alerts:
                    await send_telegram(session,f"{a} on {sym}")

            prev_market_map=market_map
            await asyncio.sleep(POLL_INTERVAL)

def main():
    print("[INFO] Starting Phase 4.1 bot...")
    asyncio.run(task_loop())

if __name__=="__main__":
    main()
