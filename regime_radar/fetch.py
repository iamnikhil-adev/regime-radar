import time

import pandas as pd
import requests
import yfinance as yf

from regime_radar.config import NOTES, START, TICKERS

JUMP = 0.25  # one-day move that gets flagged
FX_TOLERANCE = 0.015  # median gap vs ECB that triggers a warning
BEGIN, END = "<!-- data-warnings:start -->", "<!-- data-warnings:end -->"


def download() -> pd.DataFrame:
    """Daily adjusted close for all tickers, long format (date, ticker, close)."""
    raw = None
    for attempt in range(2):
        try:
            raw = yf.download(list(TICKERS.values()), start=START, auto_adjust=True, progress=False)["Close"]
        except Exception:
            raw = None
        if raw is not None and not raw.empty:
            break
        if attempt == 0:
            time.sleep(30)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data after one retry")
    names = {v: k for k, v in TICKERS.items()}
    long = raw.rename(columns=names).rename_axis("date").reset_index().melt("date", var_name="ticker", value_name="close")
    long["date"] = pd.to_datetime(long["date"]).dt.date
    return long


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (clean rows, suspicious one-day moves). Suspicious rows are kept, not deleted."""
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"]).reset_index(drop=True)
    move = df.groupby("ticker")["close"].pct_change().abs()
    flagged = df[(move > JUMP) & (df["ticker"] != "vix_in")].copy()
    flagged["move"] = move[flagged.index]
    return df, flagged


def check_usdinr(df: pd.DataFrame) -> str | None:
    """Compare the last 60 USD/INR days with ECB rates from Frankfurter. Returns a warning, or None."""
    ours = df[df["ticker"] == "usdinr"].tail(60)
    if ours.empty:
        return "USD/INR cross-check skipped: no usdinr data"
    start, end = ours["date"].min(), ours["date"].max()
    try:
        r = requests.get(f"https://api.frankfurter.app/{start}..{end}?from=USD&to=INR", timeout=20)
        r.raise_for_status()
        ecb = pd.Series({pd.to_datetime(d).date(): v["INR"] for d, v in r.json()["rates"].items()})
    except Exception as e:
        return f"USD/INR cross-check skipped: Frankfurter unavailable ({type(e).__name__})"
    ours = ours.set_index("date")["close"]
    both = pd.concat([ours, ecb], axis=1, keys=["yf", "ecb"]).dropna()
    if both.empty:
        return "USD/INR cross-check skipped: no overlapping dates"
    gap = ((both["yf"] - both["ecb"]).abs() / both["ecb"]).median()
    return f"USD/INR differs from ECB by {gap:.2%} (median, last 60 days): above 1.5%" if gap > FX_TOLERANCE else None


def write_notes(lines: list[str]) -> None:
    """Replace the auto-generated data-warnings block in NOTES.md."""
    text = NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""
    block = "\n".join([BEGIN, "## Data warnings (latest run, auto-generated)", *lines, END])
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        text = head + block + rest.split(END, 1)[1]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    NOTES.write_text(text, encoding="utf-8")
