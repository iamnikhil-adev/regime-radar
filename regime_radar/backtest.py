import numpy as np
import pandas as pd

from regime_radar.config import HORIZONS, TRAIN_END

N_BOOT = 1000


def _boot_ci(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float]:
    """90% bootstrap interval for mean(a) - mean(b). Overlapping windows are not independent,
    so this interval is optimistic (too narrow)."""
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    diff = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    lo, hi = np.percentile(diff, [5, 95])
    return float(lo), float(hi)


def backtest(df: pd.DataFrame, out_of_sample: bool = True) -> pd.DataFrame:
    """Forward returns by regime vs all days, for out-of-sample (date > TRAIN_END) or in-sample rows."""
    cut = pd.Timestamp(TRAIN_END)
    rows = df[df["date"] > cut] if out_of_sample else df[df["date"] <= cut]
    rng = np.random.default_rng(42)
    res = []
    for h in HORIZONS:
        col = f"fwd_{h}"
        valid = rows.dropna(subset=[col])
        base = valid[col].to_numpy()
        for name, g in valid.groupby("regime"):
            r = g[col].to_numpy()
            lo, hi = _boot_ci(r, base, rng)
            res.append(
                dict(regime=name, horizon=h, n=len(r), mean=r.mean(), median=np.median(r), hit_rate=(r > 0).mean(),
                     base_mean=base.mean(), base_hit_rate=(base > 0).mean(), diff=r.mean() - base.mean(),
                     ci_lo=lo, ci_hi=hi)
            )
    return pd.DataFrame(res)
