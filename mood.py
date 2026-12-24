"""Daily mood score (0-100) for every Nifty 500 stock, using the six Market Mood Index parts:
each part is compared with its 45-trading-day mean and standard deviation, mapped to 0-100,
then all parts get equal weight. Plus a check on past days.
Writes site/data.json and site/backtest.csv."""
import io, json, os, sys
from datetime import date, timedelta
from math import erf, sqrt
import numpy as np, pandas as pd, requests, yfinance as yf

LIST_URL = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"

def companies():
    """Use nifty500.csv from the repo if present, else download the official list."""
    try:
        df = pd.read_csv("nifty500.csv")
    except FileNotFoundError:
        r = requests.get(LIST_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
    return {f"{s}.NS": n for s, n in zip(df["Symbol"], df["Company Name"])}

NIFTY50_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"
# NSE list as of December 2026, used only if the download above fails
NIFTY50 = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BSE BAJAJ-AUTO BAJFINANCE BAJAJFINSV
BEL BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE
HINDALCO HINDUNILVR ICICIBANK ITC INFY INDIGO JSWSTEEL JIOFIN KOTAKBANK LT M&M MARUTI
MAXHEALTH NTPC NESTLEIND ONGC POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN SUNPHARMA TCS
TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT ULTRACEMCO""".split()

def nifty50():
    try:
        r = requests.get(NIFTY50_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        symbols = list(pd.read_csv(io.StringIO(r.text))["Symbol"])
        if len(symbols) >= 45:
            return symbols
    except Exception as e:
        print("Nifty 50 list:", type(e).__name__)
    return NIFTY50

def download(tickers):
    d = yf.download(tickers + ["^NSEI", "^INDIAVIX", "GOLDBEES.NS"], period="5y", auto_adjust=True, progress=False, threads=True)
    return d["Close"], d["Volume"]

def scale(x):
    """Distance from the 45-day mean in standard deviations, mapped to 0-100 (50 = average)."""
    z = (x - x.rolling(45).mean()) / x.rolling(45).std()
    return z.map(lambda v: 50 * (1 + erf(v / sqrt(2))), na_action="ignore")

FII = pd.Series(dtype=float)     # last downloaded FII values, kept for check.csv

def fii_net():
    """FII net open interest in index futures, from NSE's daily participant file."""
    url = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{:%d%m%Y}.csv"
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    out, fails = {}, 0
    for day in pd.bdate_range(end=date.today(), periods=110):
        try:
            r = s.get(url.format(day), timeout=15)
            if r.status_code == 404:      # market holiday
                continue
            r.raise_for_status()
            t = pd.read_csv(io.StringIO(r.text), skiprows=1)
            t.columns = t.columns.str.strip()
            row = t[t["Client Type"].str.strip() == "FII"].iloc[0]
            out[day] = float(row["Future Index Long"]) - float(row["Future Index Short"])
        except Exception as e:
            fails += 1
            print("FII", day.date(), e)
            if fails >= 5:
                break
    return pd.Series(out, dtype=float)

def market_factors(close, nifty, fii):
    """Parts that are the same for every stock. A high score always means greed."""
    vix = close["^INDIAVIX"].reindex(nifty.index).ffill()
    gold = close["GOLDBEES.NS"].reindex(nifty.index).ffill()
    m = pd.DataFrame(index=nifty.index)
    have_fii = len(fii) >= 45 and (nifty.index[-1] - fii.index[-1]).days <= 5
    if have_fii:
        m["fii"] = scale(fii).reindex(nifty.index).ffill(limit=3)
    m["volatility"] = scale(-vix)
    m["gold"] = scale(-(gold.pct_change(10, fill_method=None) - nifty.pct_change(10, fill_method=None)))
    return m

def stock_factors(c, v):
    ret = c.pct_change(fill_method=None)
    ema = lambda n: c.ewm(span=n, adjust=False, min_periods=n).mean()
    n = lambda x: x.astype(float).rolling(20).sum()
    # Modified Arms Index over 20 days: (up days / down days) / (up volume / down volume)
    arms = (n(ret > 0) / n(ret < 0)) / (n(v.where(ret > 0, 0)) / n(v.where(ret < 0, 0)))
    lo, hi = c.rolling(252, min_periods=200).min(), c.rolling(252, min_periods=200).max()
    return pd.DataFrame({
        "momentum": scale((ema(30) - ema(90)) / ema(90)),
        "breadth": scale(-arms.replace([np.inf, -np.inf], np.nan).ffill()),
        "strength": scale((c - lo) / (hi - lo)),
    })

def nifty_mood(close, volume, market, symbols):
    """One number for the Nifty 50, with price strength and breadth counted across its 50 stocks."""
    nifty = close["^NSEI"].dropna()
    cols = [f"{s}.NS" for s in symbols if f"{s}.NS" in close.columns]
    if len(cols) < 0.9 * len(symbols):
        return None
    c, v = close[cols], volume[cols]
    ret = c.pct_change(fill_method=None)
    up, down = ret > 0, ret < 0
    arms = (up.sum(axis=1) / down.sum(axis=1)) / (v.where(up, 0).sum(axis=1) / v.where(down, 0).sum(axis=1))
    hi, lo = c.rolling(252, min_periods=200).max(), c.rolling(252, min_periods=200).min()
    have = hi.notna().sum(axis=1)
    # share of stocks within 5% of their 52-week high, minus share within 5% of their low
    strength = ((c >= 0.95 * hi).sum(axis=1) - (c <= 1.05 * lo).sum(axis=1)) / have.where(have > 0)
    ema = lambda n: nifty.ewm(span=n, adjust=False, min_periods=n).mean()
    m = market.copy()
    m["momentum"] = scale((ema(30) - ema(90)) / ema(90))
    m["breadth"] = scale(-arms.replace([np.inf, -np.inf], np.nan).ffill(limit=3))
    m["strength"] = scale(strength)
    keys = [k for k in ["fii", "volatility", "momentum", "breadth", "strength", "gold"] if k in m]
    f = m[keys].dropna(subset=[k for k in keys if k != "fii"])
    if len(f) < 30 or f.index[-1] != nifty.index[-1] or f.iloc[-1].isna().any():
        return None
    score = f.mean(axis=1).round()
    return {"s": int(score.iloc[-1]), "keys": keys,
            "f": [int(x) for x in f.iloc[-1].round()],
            "h": [int(x) for x in score.iloc[-30:]]}

def write_inputs(close, volume, symbols):
    """Raw prices behind the Nifty 50 dial (site/check.csv), so anyone can recalculate it."""
    cols = [f"{s}.NS" for s in symbols if f"{s}.NS" in close.columns]
    raw = close[["^NSEI", "^INDIAVIX", "GOLDBEES.NS"]].set_axis(["nifty", "vix", "gold"], axis=1)
    raw = raw.join(close[cols].add_prefix("c_")).join(volume[cols].add_prefix("v_"))
    raw.join(FII.rename("fii")).to_csv("site/check.csv", index_label="date")

def zone(s):
    return pd.cut(s, [-1, 29.5, 49.5, 70.5, 101],
                  labels=["Extreme fear", "Fear", "Greed", "Extreme greed"])

SITE = "https://artsyharsh.github.io/growing-wealth/"

def flips(old, new):
    """Stocks that crossed 50 since the last published update: (to greed, to fear)."""
    before = {x["t"]: x["s"] for x in old["stocks"]}
    greed = [x for x in new if x["t"] in before and before[x["t"]] < 50 <= x["s"]]
    fear = [x for x in new if x["t"] in before and x["s"] < 50 <= before[x["t"]]]
    line = lambda x: f'{x["t"]}: {before[x["t"]]} → {x["s"]}'
    return [line(x) for x in greed], [line(x) for x in fear]

def messages(day, greed, fear, nifty=None):
    """Telegram allows 4096 characters per message, so split long lists."""
    lines = [f"Growing Wealth: {day}"] + (["", nifty] if nifty else [])
    for title, rows in (("डर से लालच", greed), ("लालच से डर", fear)):
        lines += ["", f"{title} ({len(rows)})"] + rows
    lines += ["", SITE]
    out = [""]
    for l in lines:
        if len(out[-1]) + len(l) > 3900:
            out.append("")
        out[-1] += l + "\n"
    return out

def nifty_flip(old, new):
    """A line for the message when the Nifty 50 number crosses 50."""
    a, b = (old or {}).get("s"), (new or {}).get("s")
    if a is None or b is None or (a < 50) == (b < 50):
        return None
    return f"Nifty 50: {'डर से लालच' if b >= 50 else 'लालच से डर'} ({a} → {b})"

def alert(day, stocks, market=None):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        print("Telegram secrets not set; no alert sent.")
        return
    try:
        old = requests.get(SITE + "data.json", timeout=30).json()
        if old["date"] < day:
            greed, fear = flips(old, stocks)
            nifty = nifty_flip(old.get("market"), market)
            texts = messages(day, greed, fear, nifty) if greed or fear or nifty else []
        elif os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":   # manual run = connection test
            texts = [f"Growing Wealth: Telegram जुड़ गया है। भाव {day} के हैं।"]
        else:                                                         # holiday or code push
            texts = []
        for text in texts:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text}, timeout=30).raise_for_status()
        print(f"Telegram: {len(texts)} message(s) sent.")
    except Exception as e:      # never stop the site update; the error text can contain the token
        print("Telegram alert failed:", type(e).__name__)

def main():
    names = companies()
    close, volume = download(list(names))
    nifty = close["^NSEI"].dropna()
    close, volume = close.loc[nifty.index], volume.loc[nifty.index]
    last = nifty.index[-1]
    global FII
    FII = fii_net()
    market = market_factors(close, nifty, FII)
    keys = [k for k in ["fii", "volatility", "momentum", "breadth", "strength", "gold"]
            if k in market or k in ("momentum", "breadth", "strength")]
    if market[["volatility", "gold"]].iloc[-1].isna().any():
        sys.exit("India VIX or gold data is missing; keeping the old site.")
    stocks, past = [], []
    for t, name in names.items():
        if t not in close or pd.isna(close[t].iloc[-1]):
            continue
        c = close[t].dropna()
        f = stock_factors(c, volume[t].reindex(c.index)).join(market.reindex(c.index))[keys]
        f = f.dropna(subset=[k for k in keys if k != "fii"])
        if len(f) < 30 or f.index[-1] != last or f.iloc[-1].isna().any():
            continue
        score = f.mean(axis=1).round()
        stocks.append({"n": name, "t": t[:-3], "s": int(score.iloc[-1]),
                       "f": [int(x) for x in f.iloc[-1].round()],
                       "h": [int(x) for x in score.iloc[-30:]]})
        # past check: return over the next 20 trading days, minus Nifty's
        fwd = c.shift(-20) / c - 1
        nf = nifty.reindex(c.index)
        excess = (fwd - (nf.shift(-20) / nf - 1)) * 100
        past.append(pd.DataFrame({"score": score, "excess": excess}).dropna())
    if len(stocks) < 0.8 * len(names):
        sys.exit(f"Only {len(stocks)} of {len(names)} stocks have data; keeping the old site.")
    p = pd.concat(past)
    bt = p.groupby(zone(p["score"]), observed=False)["excess"].agg(
        days="count", avg_vs_nifty="mean", median_vs_nifty="median",
        beat_nifty_pct=lambda x: (x > 0).mean() * 100).round(2)
    bt.to_csv("site/backtest.csv", index_label="zone")
    print(bt.to_string())
    symbols = nifty50()
    write_inputs(close, volume, symbols)
    whole = nifty_mood(close, volume, market, symbols)
    print("Nifty 50 mood:", whole and whole["s"])
    alert(str(last.date()), stocks, whole)
    with open("site/data.json", "w") as fh:
        json.dump({"date": str(last.date()), "keys": keys, "market": whole, "stocks": stocks}, fh, separators=(",", ":"))
    print(f"{len(stocks)} stocks scored for {last.date()} using {keys}")

if __name__ == "__main__":
    main()
