import duckdb
import pandas as pd

from regime_radar.config import PRICES, ROOT

INPUTS = ["ret_20", "vol_20", "dd_60", "vix", "inr_20", "corr_60_nifty_inr", "corr_60_nifty_sp", "gold_20"]


def build_features(prices: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run sql/features.sql on the prices table (default: data/prices.parquet)."""
    if prices is None:
        prices = pd.read_parquet(PRICES)
    con = duckdb.connect()  # in-memory
    con.register("prices", prices)
    out = con.execute((ROOT / "sql" / "features.sql").read_text(encoding="utf-8")).df()
    out["date"] = pd.to_datetime(out["date"])
    return out
