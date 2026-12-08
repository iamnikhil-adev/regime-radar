# Regime Radar: notes

## Decisions
- Python 3.12 pinned with uv; plain scripts, not an installable package (no build backend).
- Prices: yfinance adjusted close, long format `date, ticker, close`, saved to `data/prices.parquet` (about 330 KB).
- All 9 tickers returned data. Nifty Pharma starts 2011-01-31; the rest start in 2010.
- Features are DuckDB SQL (`sql/features.sql`): window functions only, one row per Nifty trading day. Other markets are carried forward at most 3 days.
- Rolling windows return NULL until they are full, so warm-up rows are dropped (first feature row: 2010-04-05).
- Regimes use scikit-learn GaussianMixture, not hmmlearn (fewer install problems). 4 components, full covariance, `random_state=42`. The scaler and model are fit on dates up to 2018-12-31 only.
- Regime names come from each cluster's mean in the training period, by fixed rules, so they never depend on cluster numbers.
- Backtest: out-of-sample = after 2018-12-31. Bootstrap 90% interval, 1,000 resamples, seed 42, regime days vs all days.
- The auto-generated "Data warnings" block below is rewritten on every update run. Keep other notes outside it.
- Daily workflow commits `data/prices.parquet` and `NOTES.md` only when something changed.

## Regime counts (all days, 4,092 rows, 2010-04 to 2026-12)
- Grinding down 1,615 (39%), Calm uptrend 1,437 (35%), Choppy / transition 564 (14%), High-volatility stress 477 (12%). Each is above the 5% minimum.

## Headline result (honest version)
After high-volatility days, Nifty's next 20 trading days were higher on average than after a typical day (+2.8% vs +1.0% out of sample, interval above zero). That is a rebound pattern, not a trading signal: it rests on a handful of stress episodes (2020 among them) in a mostly rising market, the windows overlap so the interval is too narrow, and it still holds at about +2.3% vs +0.9% without 2020. "Calm uptrend" days did slightly worse than average over 20 days (-0.9 points). Nothing here shows a reliable edge in direction.

## Limitations worth knowing
- The names describe the average of each cluster in 2010-2018. A cluster's label can look odd on a given day: on 2026-12-01 Nifty was up 12% in 20 days but the label was "Grinding down" (the model also uses volatility, VIX, rupee and correlation). The Today tab shows the actual numbers next to the label for this reason.
- The model was fit once on 2010-2018 and is not refit daily.
- Free data can be wrong or late. USD/INR is cross-checked against ECB rates (Frankfurter) on the last 60 days.

<!-- data-warnings:start -->
## Data warnings (latest run, auto-generated)
- Dropped (no data): ['sp500']
- Suspicious move, kept: oil 2020-04-21 45%
- Suspicious move, kept: oil 2020-04-22 38%
- Suspicious move, kept: oil 2020-04-30 25%
<!-- data-warnings:end -->
