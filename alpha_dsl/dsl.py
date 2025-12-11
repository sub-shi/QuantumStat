from dataclasses import dataclass
from typing import Dict, Any, Callable
import pandas as pd

from . import operators as op

@dataclass
class Alpha:
    name: str
    expr: str   # DSL expression string


class AlphaDSLExecutor:
    """
    Executes alpha DSL expressions on a panel dataframe.

    data: MultiIndex DataFrame with index (date, asset)
          columns: your fields (close, vwap, volume, ...)
    """
    def __init__(self, data: pd.DataFrame):
        self.data = data

    def _build_env(self, extra_fields: Dict[str, pd.Series] | None = None) -> Dict[str, Any]:
        env: Dict[str, Any] = {}

        # expose data fields as Series
        for col in self.data.columns:
            env[col] = self.data[col]

        # expose operators
        env.update({
            'ts_mean': op.ts_mean,
            'ts_delta': op.ts_delta,
            'ts_std_dev': op.ts_std_dev,
            'rank': op.rank,
            'zscore': op.zscore,
            'scale': op.scale,
            'ts_decay_exp_window': op.ts_decay_exp_window,
            'divide': op.divide,
            'neutralize': op.neutralize,
        })

        if extra_fields:
            env.update(extra_fields)

        return env

    def run(self, alpha: Alpha, extra_fields: Dict[str, pd.Series] | None = None) -> pd.Series:
        env = self._build_env(extra_fields)
        try:
            signal = eval(alpha.expr, {"__builtins__": {}}, env)
        except Exception as e:
            raise RuntimeError(f"Error executing alpha {alpha.name}: {e}")

        if not isinstance(signal, pd.Series):
            raise TypeError(f"Alpha {alpha.name} expression must return a pandas Series.")
        return signal
