import numpy as np
import pandas as pd

from regime_radar.regimes import MODEL_INPUTS, fit_model, name_regimes


def test_names_from_cluster_means():
    means = pd.DataFrame(
        {"vol_20": [0.30, 0.10, 0.15, 0.20], "ret_20": [-0.05, 0.03, -0.04, 0.001]}, index=[0, 1, 2, 3]
    )
    assert name_regimes(means) == {
        0: "High-volatility stress",
        1: "Calm uptrend",
        2: "Grinding down",
        3: "Choppy / transition",
    }


def test_naming_falls_back_when_no_calm_uptrend():
    means = pd.DataFrame({"vol_20": [0.3, 0.1, 0.15, 0.2], "ret_20": [-0.05, -0.03, -0.04, -0.01]})
    assert list(name_regimes(means).values()) == ["Regime A", "Regime B", "Regime C", "Regime D"]


def test_fit_ignores_rows_after_train_end():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2016-01-01", "2021-12-31", freq="B")
    df = pd.DataFrame(rng.normal(size=(len(dates), len(MODEL_INPUTS))), columns=MODEL_INPUTS)
    df.insert(0, "date", dates)
    scaler_a, gmm_a = fit_model(df)
    wild = df.copy()
    wild.loc[wild["date"] > "2018-12-31", MODEL_INPUTS] += 1000  # rewrite the out-of-sample period
    scaler_b, gmm_b = fit_model(wild)
    assert scaler_a.n_samples_seen_ == (df["date"] <= "2018-12-31").sum()
    assert np.allclose(scaler_a.mean_, scaler_b.mean_)
    assert np.allclose(gmm_a.means_, gmm_b.means_)
