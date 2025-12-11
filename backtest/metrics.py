import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def compute_auc(signal: pd.Series, label: pd.Series) -> float:
    df = pd.DataFrame({"signal": signal, "label": label}).dropna()
    if df["label"].nunique() < 2:
        return np.nan
    try:
        return roc_auc_score(df["label"], df["signal"])
    except Exception:
        return np.nan

def compute_ic(signal: pd.Series, future_return: pd.Series) -> float:
    df = pd.DataFrame({"signal": signal, "ret": future_return}).dropna()
    if len(df) < 10:
        return np.nan
    # rank IC
    return df["signal"].rank().corr(df["ret"].rank(), method="spearman")

def compute_basic_stats(signal: pd.Series, future_return: pd.Series) -> dict:
    """
    Minimal set of performance stats.
    """
    # treat equal-weight long top 30%, short bottom 30% per day
    df = pd.DataFrame({"signal": signal, "ret": future_return}).dropna()
    if df.empty:
        return {}

    def daily_pnl_for_day(g):
        n = len(g)
        if n < 10:
            return np.nan
        k = max(1, n // 3)
        top = g.nlargest(k, "signal")
        bot = g.nsmallest(k, "signal")
        long_ret = top["ret"].mean()
        short_ret = bot["ret"].mean()
        return (long_ret - short_ret)

    daily_pnl = df.groupby(level=0).apply(daily_pnl_for_day).dropna()
    if len(daily_pnl) < 5:
        sharpe = np.nan
    else:
        sharpe = np.sqrt(252) * daily_pnl.mean() / daily_pnl.std()

    return {
        "sharpe": sharpe,
        "mean_daily_spread": daily_pnl.mean(),
        "pnl_days": len(daily_pnl),
    }
