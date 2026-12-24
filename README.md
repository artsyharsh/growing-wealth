# Growing Wealth: Stock Mood Indicator

1. Files live at the top level; the workflow file is in `.github/workflows/`.
2. Settings > Pages > Source: **GitHub Actions**.
3. Actions > Daily mood score > **Run workflow**. The site link appears under Settings > Pages.

After that it updates itself every weekday evening. GitHub pauses schedules in a public repo after 60 days without repo activity; re-enable it in the Actions tab. Scores use closing prices, not live ticks.
If the Nifty 500 list fails to download, save it from niftyindices.com as `nifty500.csv` next to `mood.py`.

`backtest.csv` (on the site) shows how stocks in each zone did against Nifty over the next 20 trading days.
It uses today's Nifty 500 members, so companies that dropped out are missing and results look better than reality.
Prices come from Yahoo Finance through the unofficial `yfinance` package, which can fail or change without notice.
This is not investment advice.
