import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, log_loss, mean_absolute_error, precision_score, r2_score,
    recall_score, roc_auc_score, root_mean_squared_error,
)


class testing_helpers:
    """Score predictions against what actually happened.

        from testing_helpers import testing_helpers
        testing_helpers().test_metric(df, "xcsw", "csw", kind="discrete")
    """

    def test_metric(self, df, predicted, actual, kind="continuous", threshold=0.5):
        """Score a predicted column against an actual column. Rows missing either one are skipped.

        predicted, actual: column names.
        kind: "continuous" for a number, such as run value or exit velocity.
            "discrete" for a category. The actual column can be 0/1 with a predicted probability or a
            predicted 0/1, or both columns can hold labels such as pitch types.
        threshold: a predicted probability at or above this counts as a 1. It affects accuracy,
            precision, recall and f1, but not log_loss, brier or auc.

        Prints the metrics for the prediction next to a baseline, which always guesses the actual
        column's average (continuous, probabilities) or its most common value (labels).
        """
        if kind not in ("continuous", "discrete"):
            raise ValueError('kind must be "continuous" or "discrete"')
        d = pd.DataFrame({"pred": df[predicted], "actual": df[actual]}).dropna()
        if d.empty:
            raise ValueError(f"no rows have both {predicted} and {actual}")
        numeric = all(pd.api.types.is_numeric_dtype(d[c]) for c in d)
        if numeric:
            d = d.astype(float)
        y, pred = d["actual"], d["pred"]

        if kind == "continuous":
            if not numeric:
                raise ValueError("continuous needs two numeric columns")
            score, base = self._continuous_metrics, np.full(len(d), y.mean())
        elif numeric and (pred % 1 != 0).any():
            if not y.isin([0, 1]).all() or not pred.between(0, 1).all():
                raise ValueError("predicted probabilities must be 0 to 1, with an actual column of 0s and 1s")
            def score(y, p):
                return self._probability_metrics(y, p, threshold)
            base = np.full(len(d), y.mean())
        else:
            score, base = self._label_metrics, np.full(len(d), y.mode()[0])

        model, baseline = score(y, pred), score(y, base)
        print(f"{predicted} vs {actual} ({len(d):,} rows)")
        for name in model:
            print(f"  {name:<12}{model[name]:>10.4f}   (baseline {baseline[name]:.4f})")

    def _continuous_metrics(self, y, pred):
        varies = np.ptp(pred) > 0 and np.ptp(y) > 0
        return {
            "rmse": root_mean_squared_error(y, pred),
            "mae": mean_absolute_error(y, pred),
            "r2": r2_score(y, pred) if len(y) > 1 else np.nan,
            "correlation": np.corrcoef(y, pred)[0, 1] if varies else np.nan,
            "bias": np.mean(pred - y),  # above 0 means predictions run too high
        }

    def _probability_metrics(self, y, pred, threshold):
        return {
            "log_loss": log_loss(y, pred, labels=[0, 1]),
            "brier": brier_score_loss(y, pred, pos_label=1),
            "auc": roc_auc_score(y, pred) if y.nunique() == 2 else np.nan,
            **self._label_metrics(y, (np.asarray(pred) >= threshold).astype(float)),
        }

    def _label_metrics(self, y, pred):
        # 0/1 columns score the 1s. Other labels are scored one at a time, then averaged equally.
        binary = set(y) | set(pred) <= {0, 1}
        kwargs = {"average": "binary" if binary else "macro", "zero_division": 0}
        return {
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, **kwargs),
            "recall": recall_score(y, pred, **kwargs),
            "f1": f1_score(y, pred, **kwargs),
        }
