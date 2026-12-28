import io, json, os, sys
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import requests
import yfinance as yf

LIST = "ind_nifty500list.csv"
if not os.path.exists(LIST):  # upload this file by hand to avoid fetching it from NSE
    r = requests.get("https://nsearchives.nseindia.com/content/indices/" + LIST,
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    open(LIST, "w").write(r.text)
stocks = pd.read_csv(LIST)
industry = dict(zip(stocks.Symbol + ".NS", stocks.Industry))

px = yf.download(list(industry), period="2y", auto_adjust=True, progress=False)
close = px["Close"].dropna(axis=1, how="all")
close = close[close.notna().sum(axis=1) > 0.8 * close.shape[1]]
if close.shape[1] < 400:
    sys.exit(f"Only {close.shape[1]} stocks downloaded")
high = px["High"].reindex_like(close)
low = px["Low"].reindex_like(close)
ema = lambda n: close.ewm(span=n, adjust=False, min_periods=n).mean()
ema20, ema50 = ema(20), ema(50)
sma200 = close.rolling(200, min_periods=200).mean()

def pct_above(avg):
    valid = close.notna() & avg.notna()
    return ((close > avg) & valid).sum(axis=1) / valid.sum(axis=1) * 100

def series(cols):
    df = pd.DataFrame(cols).dropna().round(1).tail(260)
    return {"dates": [d.strftime("%Y-%m-%d") for d in df.index],
            "lines": {c: df[c].tolist() for c in df}}

# One function per section. Add new ones here.
def breadth():
    return series({"Above 20 EMA %": pct_above(ema20),
                   "Above 50 EMA %": pct_above(ema50),
                   "Above 200 SMA %": pct_above(sma200)})

def highs_lows():
    hi = (high > high.shift().rolling(252, min_periods=252).max()).sum(axis=1)
    lo = (low < low.shift().rolling(252, min_periods=252).min()).sum(axis=1)
    return series({"New 52-week highs": hi.iloc[252:], "New 52-week lows": lo.iloc[252:]})

def industries():
    last = close.iloc[-1]
    df = pd.DataFrame({"Industry": pd.Series(industry).reindex(close.columns)})
    for name, avg in [("Above 20 EMA %", ema20), ("Above 50 EMA %", ema50), ("Above 200 SMA %", sma200)]:
        a = avg.iloc[-1]
        df[name] = (last > a).astype(float).where(last.notna() & a.notna()) * 100
    g = df.groupby("Industry")
    t = g.mean().round(0).fillna(0)
    t.insert(0, "Stocks", g.size())
    t = t.sort_values("Above 50 EMA %", ascending=False).reset_index()
    return {"columns": list(t.columns), "rows": t.values.tolist()}

data = {"updated": datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M IST"),
        "stocks": int(close.shape[1]),
        "breadth": breadth(), "highs_lows": highs_lows(), "industries": industries()}
json.dump(data, open("data.json", "w"), allow_nan=False)
