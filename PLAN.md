# Regime Radar: build plan

A daily dashboard that answers one question: **what kind of market are we in today?**
It pulls free market data, stores it, computes features with SQL window functions,
groups days into regimes with a simple ML model, and shows an honest backtest of what
each regime historically did next. Educational only, never investment advice.

This plan is written for the session that builds it. Follow it in order. Every step ends
with a check; do not move on until the check passes.

---

## 0. Working rules (read first)

**Autonomy.** You have full permission to create files, install packages, run commands,
commit, create the GitHub repo and push. Do not ask the user for confirmation on routine
steps. Make sensible decisions yourself and note them in `NOTES.md` (one line each).

**Only interrupt the user when you truly cannot continue without them.** Exactly these cases:
1. A login, sign-up or authorization only they can do (for example Streamlit Community
   Cloud deploy, step 11).
2. Anything that would cost money. Never pay for anything, never enter payment details.
3. Making something public (a public repo or public post). The repo stays **private**.
4. A data source that is completely unavailable after you tried the fallbacks in this plan.
For anything else (a failing test, a library error, a design detail), solve it yourself.
When you do interrupt, ask one short, specific question and say what you already tried.

**Safety.**
- Never commit secrets. This project needs no API keys. If you ever create a `.env`, it
  must be in `.gitignore`.
- Never put personal data (names, emails) in code, data or commits beyond what git config
  already uses.
- Do not touch any folder outside `C:\Users\Nikhil\Desktop\Projects\RegimeRadar`.

**Style (keep it lean).** Smallest code that works. No abstractions, options or config nobody
needs. Comment only the "why". New logic (a calculation, a parser, the backtest) gets a test.
Plain English in all user-facing text: short sentences, no jargon without a one-line
explanation.

**Environment.** Windows 11, Git Bash and PowerShell available. Python via `uv`
(installed). `gh` CLI is logged in as `iamnikhil-adev`.

---

## 1. Project setup

1. In this folder run `git init -b main`.
2. Create the Python project with uv, pinned to **Python 3.12** (3.14 lacks wheels for some
   libraries): `uv init --python 3.12 --no-readme` then `uv python pin 3.12`.
3. Add dependencies:
   `uv add pandas duckdb yfinance scikit-learn plotly streamlit pyarrow requests`
   and dev: `uv add --dev pytest`.
4. Layout (create only these):
   ```
   regime_radar/
     __init__.py
     config.py        # tickers, dates, constants
     fetch.py         # download + validate prices
     features.py      # runs the SQL, returns the feature table
     regimes.py       # model fit, labels, regime names
     backtest.py      # forward returns by regime
     update.py        # entry point: fetch -> save parquet
   sql/
     features.sql     # window-function SQL (the analyst showcase)
   app.py             # Streamlit dashboard
   tests/
   data/prices.parquet   # committed; small
   .github/workflows/update.yml
   ```
5. `.gitignore`: `.venv/`, `__pycache__/`, `.pytest_cache/`, `*.duckdb`, `.env*`, `.streamlit/secrets.toml`.

**Check:** `uv run python -c "import duckdb, yfinance, sklearn, streamlit"` prints nothing and exits 0.

---

## 2. Config (`regime_radar/config.py`)

Tickers (Yahoo Finance symbols), start date `2010-01-01`:

| Key | Symbol | Meaning |
|---|---|---|
| nifty | `^NSEI` | Nifty 50 |
| sp500 | `^GSPC` | S&P 500 |
| vix_in | `^INDIAVIX` | India VIX (starts ~2008) |
| gold | `GC=F` | Gold futures |
| oil | `CL=F` | WTI crude futures |
| usdinr | `INR=X` | USD/INR |
| eurusd | `EURUSD=X` | EUR/USD |
| nifty_it | `^CNXIT` | Nifty IT |
| nifty_pharma | `^CNXPHARMA` | Nifty Pharma |

If a symbol returns no data, drop it, note it in `NOTES.md`, and continue. Only `nifty`,
`usdinr` and `vix_in` are required; if one of those fails after the fallback in step 3, that is
interrupt case 4.

Constants: `TRAIN_END = "2018-12-31"` (model fit period ends here; everything after is
out-of-sample), `N_REGIMES = 4`, horizons `[5, 20]` trading days.

---

## 3. Fetch and validate (`fetch.py`, `update.py`)

1. Download daily **adjusted close** for all tickers with `yfinance.download(..., auto_adjust=True)`.
2. Reshape to long format: columns `date` (date), `ticker` (str key from the table above), `close` (float).
3. Validation, in this order:
   - drop rows with missing, zero or negative `close`;
   - drop duplicate (date, ticker) rows, keeping the last;
   - flag any one-day move larger than 25% (except `vix_in`, which can jump) and write those
     rows to `NOTES.md` as "suspicious moves, kept" (do not silently delete them);
   - **cross-check USD/INR** against the free ECB rates from Frankfurter
     (`https://api.frankfurter.app/{start}..{end}?from=USD&to=INR`) on the last 60 days.
     If the median absolute difference is above 1.5%, write a warning to `NOTES.md`.
     If Frankfurter is down, skip with a note (do not fail).
4. Save to `data/prices.parquet` (sorted by ticker, date).
5. `update.py` = fetch + validate + save, runnable as `uv run python -m regime_radar.update`.
6. If yfinance fails completely, retry once after 30 seconds. If it still fails, keep the
   existing parquet and exit non-zero with a clear message (the scheduled job must not wipe data).

**Tests (`tests/test_fetch.py`)**: validation on a small hand-made DataFrame: negatives dropped,
duplicates removed, a 30% jump flagged but kept.

**Check:** the parquet exists, has every required ticker, and Nifty has rows from 2010 to the
latest trading day.

---

## 4. Features in SQL (`sql/features.sql`, `features.py`)

This is the core analyst showcase. Do it in **DuckDB SQL with window functions**, not pandas.

1. `features.py` loads `data/prices.parquet` into an in-memory DuckDB, runs `sql/features.sql`,
   returns a DataFrame.
2. Pivot to one row per trading day of Nifty (join other tickers on date; carry the last known
   value forward at most 3 days for markets with different holidays, using
   `LAST_VALUE(... IGNORE NULLS) OVER (... ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)`).
3. Compute, per day t, using **only data up to and including t**:
   - `ret_20`: Nifty 20-day return
   - `vol_20`: Nifty 20-day realized volatility of daily log returns, annualized (x sqrt(252))
   - `dd_60`: Nifty drawdown from its 60-day high
   - `vix`: India VIX level
   - `inr_20`: USD/INR 20-day % change
   - `corr_60_nifty_inr`: 60-day rolling correlation of Nifty and USD/INR daily returns (`CORR() OVER`)
   - `corr_60_nifty_sp`: same for Nifty and S&P 500
   - `gold_20`: gold 20-day return
   - forward returns (for the backtest only, never as model inputs): `fwd_5`, `fwd_20` = Nifty
     return from t to t+5 / t+20 using `LEAD()`.
4. Drop the warm-up rows where any input feature is null.

**Tests (`tests/test_features.py`)**: build a tiny synthetic price series (e.g. +1% per day) and
assert exact values of `ret_20`, `dd_60` and `fwd_5` for a known row. Plus a **no look-ahead
test**: change a price far in the future and assert that every model input for earlier days is
unchanged (only `fwd_*` may change).

**Check:** tests pass; the feature table has roughly 3,500+ rows from ~2010 to now.

---

## 5. Regimes (`regimes.py`)

1. Model inputs: `ret_20, vol_20, dd_60, vix, inr_20, corr_60_nifty_inr`.
2. Standardize with `StandardScaler` **fit on training rows only** (date <= `TRAIN_END`).
3. Fit `sklearn.mixture.GaussianMixture(n_components=4, covariance_type="full", random_state=42)`
   on training rows only. Predict labels for all rows. Use GaussianMixture, not hmmlearn
   (fewer install problems; note this choice in `NOTES.md`).
4. **Name regimes automatically** from each cluster's mean (in original units) so names never
   depend on random cluster numbers. Rules, applied in order:
   - highest mean `vol_20` -> "High-volatility stress"
   - of the rest, lowest `vol_20` with positive `ret_20` -> "Calm uptrend"
   - of the rest, the one with the most negative `ret_20` -> "Grinding down"
   - the remaining one -> "Choppy / transition"
   If a rule cannot decide (ties), fall back to "Regime A/B/C/D" and log it.
5. Return the feature table with `regime` (name) and `prob` (max posterior probability).

**Tests (`tests/test_regimes.py`)**: naming function on hand-made cluster means returns the
expected names; the scaler and model never see post-`TRAIN_END` rows (assert on the fit inputs).

**Check:** each regime has at least 5% of days; print counts per regime into `NOTES.md`.

---

## 6. Honest backtest (`backtest.py`)

For each regime and each horizon (5, 20 days), **out-of-sample rows only** (date > `TRAIN_END`):
- `n` (number of days), mean forward return, median, hit rate (share of days with positive
  forward return),
- the same numbers for **all** out-of-sample days (the baseline),
- difference vs baseline, with a **bootstrap 90% confidence interval** for the mean difference
  (1,000 resamples, fixed seed). Note in plain English that overlapping windows make days
  not independent, so intervals are optimistic.
Also report the in-sample table separately, clearly labeled "in-sample (optimistic)".

**Tests (`tests/test_backtest.py`)**: on a hand-made table with known returns, assert mean, hit
rate and n; assert only out-of-sample rows are used.

**Check:** tables print; write the headline result (one honest sentence, e.g. "High-volatility
days were followed by wider swings but no reliable edge in direction") into `NOTES.md`.
Do not overclaim. If nothing is significant, say so.

---

## 7. Dashboard (`app.py`, Streamlit)

Load data once with `@st.cache_data`. Pages via `st.tabs`, in this order:
1. **Today**: the latest regime in a large heading, its probability, a short rule-based
   explanation built from today's features (e.g. "Volatility is in the top 20% of the last 10
   years and the rupee weakened 2% this month"). Show the date the data is from.
2. **History**: Nifty price line, background shaded by regime (Plotly), with a range slider.
3. **Correlations**: rolling 60-day correlation lines (Nifty vs USD/INR, Nifty vs S&P 500);
   a short note on what a rising correlation means.
4. **Backtest**: the out-of-sample table (per regime vs baseline, both horizons) with the
   confidence intervals; the in-sample table in a collapsed expander labeled optimistic.
5. **Method & limits**: how it works in 6 plain bullets (data, SQL features, model, naming,
   backtest, limits), the data sources, and the disclaimer.

Disclaimer at the bottom of every tab: "Educational project. Not investment advice. Free data
can be wrong or late."

Keep visuals clean: one accent color, readable fonts, light and dark both fine (Streamlit
theme). No external images.

**Check:** `uv run streamlit run app.py` starts; open it in the built-in browser and confirm
every tab renders without errors; take one screenshot per tab into the scratch folder and look
at them; fix anything that looks broken or empty.

---

## 8. Daily refresh (`.github/workflows/update.yml`)

GitHub Actions, schedule `cron: "30 12 * * 1-5"` (after Indian market close) plus
`workflow_dispatch`:
1. checkout, set up uv + Python 3.12, `uv sync`,
2. `uv run python -m regime_radar.update`,
3. if `data/prices.parquet` changed, commit as `github-actions[bot]` with message
   `data: daily update` and push. Grant `permissions: contents: write`.
The job must not fail the repo if markets were closed (no change = no commit, exit 0).

**Check:** run the workflow once with `gh workflow run update.yml` after pushing (step 10) and
confirm it succeeds (`gh run list`, `gh run view`).

---

## 9. Quality pass

1. `uv run pytest -q`: all green.
2. Re-read every user-facing string for plain English and no overclaiming.
3. Confirm `git status` is clean of secrets and large files (parquet should be a few MB at most).

---

## 10. GitHub

1. Commit in small, clear steps along the way (no AI attribution lines in messages).
2. Create a **private** repo and push: `gh repo create regime-radar --private --source=. --remote=origin --push --description "Daily market regime dashboard: SQL features, clustering, honest backtest"`.
3. Run the workflow once (step 8 check).

---

## 11. Deploy (the one expected interruption)

Target: **Streamlit Community Cloud** (free), from the private GitHub repo, main file `app.py`.
This needs the user to sign in at share.streamlit.io with GitHub and click deploy, which you
cannot do. When everything else is done and green, interrupt the user once with exact steps:
1. go to https://share.streamlit.io, sign in with GitHub,
2. New app -> repo `iamnikhil-adev/regime-radar`, branch `main`, file `app.py`,
3. Deploy, then send back the app URL.
If Streamlit Cloud cannot deploy a private repo on the free plan, tell the user that and ask
whether to make the repo public (do not do it yourself).
After they send the URL, open it, check every tab works, and report.

---

## 12. Done means

- Tests green, dashboard renders every tab with real data, daily workflow ran once successfully.
- Private repo pushed, clean history, no secrets.
- `NOTES.md` lists decisions, data warnings and the honest headline result.
- Deployed URL checked (after the user's one deploy step).
- Final report to the user: the link, what each tab shows, the headline result in one
  sentence, and anything not verified. No README yet: the user will set it up later.
