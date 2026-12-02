-- One row per Nifty trading day. Every input feature uses only data up to and including that day.
-- Only fwd_5 / fwd_20 look ahead (LEAD). They exist for the backtest and are never model inputs.
WITH spine AS (
    SELECT date FROM prices WHERE ticker = 'nifty'
),
wide AS (  -- pivot long -> wide, joined on the Nifty calendar
    SELECT s.date,
           MAX(close) FILTER (WHERE ticker = 'nifty')  AS nifty,
           MAX(close) FILTER (WHERE ticker = 'sp500')  AS sp500,
           MAX(close) FILTER (WHERE ticker = 'vix_in') AS vix,
           MAX(close) FILTER (WHERE ticker = 'gold')   AS gold,
           MAX(close) FILTER (WHERE ticker = 'usdinr') AS usdinr
    FROM spine s LEFT JOIN prices p USING (date)
    GROUP BY s.date
),
filled AS (  -- other markets have different holidays: carry the last value forward at most 3 days
    SELECT date, nifty,
           LAST_VALUE(sp500  IGNORE NULLS) OVER w AS sp500,
           LAST_VALUE(vix    IGNORE NULLS) OVER w AS vix,
           LAST_VALUE(gold   IGNORE NULLS) OVER w AS gold,
           LAST_VALUE(usdinr IGNORE NULLS) OVER w AS usdinr
    FROM wide
    WINDOW w AS (ORDER BY date ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
),
daily AS (  -- daily returns
    SELECT *,
           nifty  / LAG(nifty)  OVER o - 1 AS r_nifty,
           sp500  / LAG(sp500)  OVER o - 1 AS r_sp,
           usdinr / LAG(usdinr) OVER o - 1 AS r_inr,
           LN(nifty / LAG(nifty) OVER o)   AS lr_nifty
    FROM filled
    WINDOW o AS (ORDER BY date)
),
feat AS (  -- rolling features; CASE guards make the warm-up rows NULL instead of using a short window
    SELECT date, nifty, vix,
           nifty / LAG(nifty, 20) OVER o - 1 AS ret_20,
           CASE WHEN COUNT(lr_nifty) OVER w20 = 20
                THEN STDDEV_SAMP(lr_nifty) OVER w20 * SQRT(252) END AS vol_20,
           CASE WHEN COUNT(nifty) OVER w60 = 60
                THEN nifty / MAX(nifty) OVER w60 - 1 END AS dd_60,
           usdinr / LAG(usdinr, 20) OVER o - 1 AS inr_20,
           CASE WHEN COUNT(r_inr) OVER w60 = 60
                THEN CORR(r_nifty, r_inr) OVER w60 END AS corr_60_nifty_inr,
           CASE WHEN COUNT(r_sp) OVER w60 = 60
                THEN CORR(r_nifty, r_sp) OVER w60 END AS corr_60_nifty_sp,
           gold / LAG(gold, 20) OVER o - 1 AS gold_20,
           LEAD(nifty, 5)  OVER o / nifty - 1 AS fwd_5,
           LEAD(nifty, 20) OVER o / nifty - 1 AS fwd_20
    FROM daily
    WINDOW o   AS (ORDER BY date),
           w20 AS (ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
           w60 AS (ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW)
)
SELECT * FROM feat
WHERE ret_20 IS NOT NULL AND vol_20 IS NOT NULL AND dd_60 IS NOT NULL AND vix IS NOT NULL
  AND inr_20 IS NOT NULL AND corr_60_nifty_inr IS NOT NULL AND corr_60_nifty_sp IS NOT NULL
  AND gold_20 IS NOT NULL
ORDER BY date
