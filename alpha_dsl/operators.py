import numpy as np
import pandas as pd

def ts_mean(x: pd.Series, window: int) -> pd.Series:
    return x.groupby(level=1).rolling(window).mean().droplevel(0)

def ts_delta(x: pd.Series, lag: int) -> pd.Series:
    return x.groupby(level=1).diff(lag)

def ts_std_dev(x: pd.Series, window: int) -> pd.Series:
    return x.groupby(level=1).rolling(window).std().droplevel(0)

def rank(x: pd.Series) -> pd.Series:
    # cross-sectional rank by date
    return x.groupby(level=0).rank(pct=True)

def zscore(x: pd.Series) -> pd.Series:
    g = x.groupby(level=0)
    return (x - g.transform("mean")) / g.transform("std")

def scale(x: pd.Series) -> pd.Series:
    # scale to unit abs sum per day
    g = x.groupby(level=0)
    return x / g.transform(lambda s: s.abs().sum())

def ts_decay_exp_window(x: pd.Series, window: int, factor: float = 0.8) -> pd.Series:
    # simple exponential decay rolling mean
    # for minimal version, approximate with EWMA:
    return x.groupby(level=1).ewm(alpha=1-factor, adjust=False).mean()

def divide(x: pd.Series, y: pd.Series) -> pd.Series:
    return x / y

def neutralize(x: pd.Series, by: pd.Series) -> pd.Series:
    """
    Cross-sectionally neutralize x wrt 'by' via simple regression:
    x = a + b*by + residual => return residual
    """
    idx = x.index
    dates = idx.get_level_values(0)
    assets = idx.get_level_values(1)

    df = pd.DataFrame({
        "x": x,
        "by": by.reindex(idx)
    })

    def _neutralize_day(g):
        if g["by"].nunique() <= 1:
            return g["x"]
        X = np.vstack([np.ones(len(g)), g["by"].values]).T
        y = g["x"].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ beta
        resid = y - fitted
        return pd.Series(resid, index=g.index)

    res = df.groupby(dates).apply(_neutralize_day)
    res.index = idx
    return res
