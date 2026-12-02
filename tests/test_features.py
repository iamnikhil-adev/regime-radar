import datetime as dt

import numpy as np
import pandas as pd
import pytest

from regime_radar.features import INPUTS, build_features

N = 120


def make_prices(nifty: np.ndarray) -> pd.DataFrame:
    """Synthetic prices for every required ticker; the others get seeded noise so correlations exist."""
    rng = np.random.default_rng(0)
    days = [dt.date(2020, 1, 1) + dt.timedelta(days=i) for i in range(N)]
    series = {"nifty": nifty}
    for k in ["sp500", "vix_in", "gold", "usdinr"]:
        series[k] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
    return pd.DataFrame([(d, k, v[i]) for k, v in series.items() for i, d in enumerate(days)], columns=["date", "ticker", "close"])


def test_exact_values_on_known_rows():
    nifty = 100 * 1.01 ** np.arange(N)
    nifty[79] = nifty[78] * 0.9  # a 10% one-day drop
    f = build_features(make_prices(nifty)).set_index("date")
    day = lambda i: pd.Timestamp(dt.date(2020, 1, 1) + dt.timedelta(days=i))
    assert f.loc[day(70), "ret_20"] == pytest.approx(1.01**20 - 1)
    assert f.loc[day(70), "fwd_5"] == pytest.approx(1.01**5 - 1)
    assert f.loc[day(79), "dd_60"] == pytest.approx(-0.1)  # drop from the 60-day high
    assert f.loc[day(70), "dd_60"] == pytest.approx(0.0)  # at a new high


def test_no_look_ahead():
    nifty = 100 * 1.01 ** np.arange(N)
    base = build_features(make_prices(nifty))
    changed = nifty.copy()
    changed[-1] *= 3  # rewrite the last day only
    alt = build_features(make_prices(changed))
    past = base["date"] < base["date"].max()
    pd.testing.assert_frame_equal(base.loc[past, ["date", *INPUTS]], alt.loc[past, ["date", *INPUTS]])
    assert not np.isclose(base["fwd_5"].iloc[-6], alt["fwd_5"].iloc[-6])  # only fwd_* may move
