import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from regime_radar.config import N_REGIMES, TRAIN_END

MODEL_INPUTS = ["ret_20", "vol_20", "dd_60", "vix", "inr_20", "corr_60_nifty_inr"]
FALLBACK = ["Regime A", "Regime B", "Regime C", "Regime D"]


def name_regimes(means: pd.DataFrame) -> dict[int, str]:
    """Map cluster number -> readable name from each cluster's mean (original units).
    Rules in order; if one cannot decide (no candidate or a tie) all clusters get generic names."""
    left = means.copy()
    names: dict[int, str] = {}

    def pick(col: str, how: str, name: str, pool: pd.DataFrame) -> bool:
        if pool.empty:
            return False
        best = pool[col].max() if how == "max" else pool[col].min()
        hit = pool.index[np.isclose(pool[col], best)]
        if len(hit) != 1:
            return False
        names[hit[0]] = name
        return True

    ok = pick("vol_20", "max", "High-volatility stress", left)
    left = left.drop(names, errors="ignore")
    ok = ok and pick("vol_20", "min", "Calm uptrend", left[left["ret_20"] > 0])
    left = left.drop(names, errors="ignore")
    ok = ok and pick("ret_20", "min", "Grinding down", left)
    left = left.drop(names, errors="ignore")
    if ok and len(left) == 1:
        names[left.index[0]] = "Choppy / transition"
        return names
    print("Regime naming fell back to generic names (a rule could not decide).")
    return dict(zip(sorted(means.index), FALLBACK))


def fit_model(df: pd.DataFrame) -> tuple[StandardScaler, GaussianMixture]:
    """Fit scaler and mixture on training rows only (date <= TRAIN_END)."""
    train = df.loc[df["date"] <= pd.Timestamp(TRAIN_END), MODEL_INPUTS]
    scaler = StandardScaler().fit(train)
    gmm = GaussianMixture(n_components=N_REGIMES, covariance_type="full", random_state=42).fit(scaler.transform(train))
    return scaler, gmm


def assign_regimes(df: pd.DataFrame) -> pd.DataFrame:
    """Adds `regime` (name) and `prob` (confidence of that label) to the feature table."""
    scaler, gmm = fit_model(df)
    x = scaler.transform(df[MODEL_INPUTS])
    out = df.copy()
    out["cluster"] = gmm.predict(x)
    out["prob"] = gmm.predict_proba(x).max(axis=1)
    names = name_regimes(out[out["date"] <= pd.Timestamp(TRAIN_END)].groupby("cluster")[MODEL_INPUTS].mean())
    out["regime"] = out["cluster"].map(names)
    return out.drop(columns="cluster")
