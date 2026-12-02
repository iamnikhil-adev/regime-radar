from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRICES = ROOT / "data" / "prices.parquet"
NOTES = ROOT / "NOTES.md"

START = "2010-01-01"
TICKERS = {
    "nifty": "^NSEI",
    "sp500": "^GSPC",
    "vix_in": "^INDIAVIX",
    "gold": "GC=F",
    "oil": "CL=F",
    "usdinr": "INR=X",
    "eurusd": "EURUSD=X",
    "nifty_it": "^CNXIT",
    "nifty_pharma": "^CNXPHARMA",
}
REQUIRED = ["nifty", "usdinr", "vix_in"]

TRAIN_END = "2018-12-31"  # model fits on data up to here; later rows are out-of-sample
N_REGIMES = 4
HORIZONS = [5, 20]
