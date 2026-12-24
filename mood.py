"""Daily mood score (0-100) for every Nifty 500 stock, plus a check on past days.
Writes site/data.json and site/backtest.csv."""
import io, json, sys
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

def download(tickers):
    d = yf.download(tickers + ["^NSEI"], period="5y", auto_adjust=True, progress=False, threads=True)
    return d["Close"], d["Volume"]

def rank(s):
    """Where today's value stands within the stock's own past year (no future data)."""
    return s.rolling(252, min_periods=200).rank(pct=True) * 100

def factors(c, v, nifty):
    ret = c.pct_change(fill_method=None)
    ema = lambda n: c.ewm(span=n, adjust=False, min_periods=n).mean()
    up = v.where(ret > 0, 0).rolling(20).sum() / v.rolling(20).sum()
    lo, hi = c.rolling(252, min_periods=200).min(), c.rolling(252, min_periods=200).max()
    return pd.DataFrame({
        "calm": rank(-ret.rolling(20).std()),
        "momentum": rank((ema(30) - ema(90)) / ema(90)),
        "volume": rank(up),
        "range52": (c - lo) / (hi - lo) * 100,
        "vsnifty": rank(c.pct_change(10, fill_method=None) - nifty.pct_change(10, fill_method=None)),
    })

def zone(s):
    return pd.cut(s, [-1, 29.5, 44.5, 55.5, 70.5, 101],
                  labels=["Extreme fear", "Fear", "Neutral", "Greed", "Extreme greed"])

def main():
    names = companies()
    close, volume = download(list(names))
    nifty = close["^NSEI"].dropna()
    close, volume = close.loc[nifty.index], volume.loc[nifty.index]
    last = nifty.index[-1]
    stocks, past = [], []
    for t, name in names.items():
        if t not in close or pd.isna(close[t].iloc[-1]):
            continue
        c = close[t].dropna()
        f = factors(c, volume[t].reindex(c.index), nifty.reindex(c.index)).dropna()
        if len(f) < 30 or f.index[-1] != last:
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
    with open("site/data.json", "w") as fh:
        json.dump({"date": str(last.date()), "stocks": stocks}, fh, separators=(",", ":"))
    print(f"{len(stocks)} stocks scored for {last.date()}")

if __name__ == "__main__":
    main()
