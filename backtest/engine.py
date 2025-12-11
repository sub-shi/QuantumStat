from dataclasses import dataclass
from typing import Dict, Any
import pandas as pd

from alpha_dsl.dsl import Alpha, AlphaDSLExecutor
from .metrics import compute_auc, compute_ic, compute_basic_stats

@dataclass
class AlphaResult:
    alpha: Alpha
    metrics: Dict[str, Any]


class AlphaBacktester:
    def __init__(self, data: pd.DataFrame, future_return_col: str = "ret_1d"):
        """
        data: MultiIndex DataFrame (date, asset)
              must contain future_return_col and any fields used in alphas
        """
        self.data = data
        self.future_return_col = future_return_col
        self.executor = AlphaDSLExecutor(data)

        # build labels for AUC
        self.labels = (self.data[future_return_col] > 0).astype(int)
        self.future_return = self.data[future_return_col]

    def evaluate_alpha(self, alpha: Alpha) -> AlphaResult:
        signal = self.executor.run(alpha)

        auc = compute_auc(signal, self.labels)
        ic = compute_ic(signal, self.future_return)
        stats = compute_basic_stats(signal, self.future_return)

        metrics: Dict[str, Any] = {
            "auc": auc,
            "ic": ic,
        }
        metrics.update(stats)

        return AlphaResult(alpha=alpha, metrics=metrics)
