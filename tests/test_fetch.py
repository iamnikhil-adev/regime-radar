import datetime as dt

import pandas as pd

from regime_radar.fetch import validate


def d(n):
    return dt.date(2024, 1, n)


def test_validate_drops_dupes_flags_jump_keeps_it():
    df = pd.DataFrame(
        {
            "date": [d(1), d(2), d(3), d(4), d(5), d(5), d(6)],
            "ticker": ["nifty"] * 7,
            "close": [100.0, -5.0, 0.0, 100.0, 100.0, 130.0, None],
        }
    )
    clean, flagged = validate(df)
    assert (clean["close"] > 0).all()  # negative, zero and missing dropped
    assert clean["date"].is_unique  # duplicate day removed, last kept
    assert clean[clean["date"] == d(5)]["close"].iloc[0] == 130.0
    assert list(flagged["date"]) == [d(5)]  # 30% jump flagged...
    assert d(5) in set(clean["date"])  # ...but kept


def test_vix_jump_not_flagged():
    df = pd.DataFrame({"date": [d(1), d(2)], "ticker": ["vix_in"] * 2, "close": [10.0, 20.0]})
    assert validate(df)[1].empty
