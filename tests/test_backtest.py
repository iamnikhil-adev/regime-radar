import pandas as pd
import pytest

from regime_radar.backtest import backtest


def table():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-06-01", "2019-01-02", "2019-01-03", "2019-01-04", "2019-01-07"]),
            "regime": ["A", "A", "A", "B", "B"],
            "fwd_5": [9.0, 0.02, -0.01, 0.03, 0.01],  # first row is in-sample: huge on purpose
            "fwd_20": [9.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


def test_out_of_sample_stats_and_exclusion():
    r = backtest(table())
    a = r[(r["regime"] == "A") & (r["horizon"] == 5)].iloc[0]
    assert a["n"] == 2  # the 2018 row is excluded
    assert a["mean"] == pytest.approx(0.005)
    assert a["hit_rate"] == 0.5
    assert a["base_mean"] == pytest.approx(0.0125)
    assert a["diff"] == pytest.approx(0.005 - 0.0125)
    assert a["ci_lo"] <= a["diff"] <= a["ci_hi"]


def test_in_sample_uses_only_early_rows():
    r = backtest(table(), out_of_sample=False)
    assert list(r["regime"]) == ["A", "A"] and (r["n"] == 1).all()
