import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss, log_loss, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV
from xgboost import XGBClassifier, XGBRegressor

# Settings tune() tries for the default XGBoost model. Pass your own `space` for any other model.
SEARCH_SPACE = {
    "n_estimators": randint(100, 800),
    "learning_rate": loguniform(0.02, 0.2),
    "max_depth": randint(3, 9),
    "min_child_weight": loguniform(1, 500),
    "subsample": uniform(0.5, 0.5),  # 0.5 to 1.0
    "colsample_bytree": uniform(0.5, 0.5),
}


class ml_helpers:
    """Split, tune, train, score and save any scikit-learn style model. XGBoost is the default.

    One step at a time:
        from ml_helpers import ml_helpers
        ml = ml_helpers(["release_speed", "pfx_x", "pfx_z"], "is_whiff")
        train, test = ml.split_by_season(df, 2025)  # 1. hold out a season
        ml.tune(train, group="pitcher")             # 2. optional: search for settings
        ml.train(train)                             # 3. fit on all training rows
        ml.evaluate(test)                           # 4. score on the held-out rows
        ml.plot_calibration(test)                   #    do the predicted chances match what happened
        ml.importance(test)                         # 5. what the model relies on, as a table
        ml.plot_shap(test)                          #    which way each feature pushes each pitch
        ml.plot_pdp(test)                           #    average prediction across each feature
        ml.save("whiff.joblib")

    Any other model works the same way. Give it a search space if you want to tune it:
        ml = ml_helpers(features, "is_whiff", model=RandomForestClassifier(n_jobs=-1))
        ml.tune(train, space={"max_depth": randint(3, 20), "min_samples_leaf": randint(5, 200)})

    Predict, from any notebook (import ml_helpers first):
        ml = ml_helpers.load("whiff.joblib")
        df["xwhiff"] = ml.predict(df)
    """

    def __init__(self, features, target, task="classification", model=None, random_state=42, device="cpu"):
        """
        features: list of numeric columns. XGBoost accepts missing values, many other models do not.
        target: column to predict.
        task: "classification" for a 0/1 target, or "regression" for a number.
        model: any unfitted scikit-learn style model or Pipeline. None means XGBoost.
        device: "cpu", or "cuda" to train on an NVIDIA GPU. Only used by the default XGBoost model.
        """
        if task not in ("classification", "regression"):
            raise ValueError('task must be "classification" or "regression"')
        self.features = list(features)
        self.target = target
        self.task = task
        self.base_model = model
        self.random_state = random_state
        self.device = device
        self.params = {}  # filled in by tune()

    # Step 1
    def split_by_season(self, df, test_season, col="game_year"):
        """Train on every season before test_season and test on test_season. Later seasons are dropped."""
        return df[df[col] < test_season].copy(), df[df[col] == test_season].copy()

    def split_by_group(self, df, group="pitcher", test_size=0.2):
        """Random split that keeps each player (or any other group) entirely in train or in test."""
        splitter = GroupShuffleSplit(1, test_size=test_size, random_state=self.random_state)
        train, test = next(splitter.split(df, groups=df[group]))
        return df.iloc[train].copy(), df.iloc[test].copy()

    # Step 2
    def tune(self, df, n_iter=20, tune_rows=200_000, group=None, n_splits=5, space=None):
        """Random search with cross-validation. train() then uses the best settings, which are returned.

        n_iter: number of settings tried.
        tune_rows: rows sampled for the search, to keep it fast.
        group: column such as "pitcher" whose rows must stay in the same fold.
        space: settings to search, as {"setting": distribution or list}. Required for your own model.
        Sets self.params and self.cv_score (log loss, or RMSE for regression; lower is better).
        """
        if space is None and self.base_model is not None:
            raise ValueError("pass a `space` to tune your own model")
        df = self._labeled(df)
        df = df.sample(min(tune_rows, len(df)), random_state=self.random_state)
        search = RandomizedSearchCV(
            self._new_model(), space or SEARCH_SPACE, n_iter=n_iter, refit=False,
            scoring=self._scoring(),
            cv=self._folds(group, n_splits), random_state=self.random_state,
        )
        search.fit(self._X(df), df[self.target], groups=None if group is None else df[group])
        self.params = search.best_params_
        self.cv_score = -search.best_score_
        return self.params

    # Step 3
    def train(self, df, **params):
        """Fit on df and return the model. Any params given here override the ones from tune().

        For a finer final XGBoost fit, lower the learning rate and add trees:
            ml.train(train, learning_rate=ml.params["learning_rate"] * 0.2, n_estimators=1000)
        """
        df = self._labeled(df)
        self.model = self._new_model(**{**self.params, **params})
        self.model.fit(self._X(df), df[self.target])
        self.train_mean = df[self.target].mean()  # the baseline in evaluate()
        return self.model

    def out_of_fold(self, df, group=None, n_splits=5):
        """Predict every row with a model that did not train on it, using the current settings.

        Use this instead of predict() to get honest predictions for the training rows themselves.
        Does not change self.model. Rows with no target are left out.
        """
        df = self._labeled(df)
        X, y = self._X(df), df[self.target]
        pred = pd.Series(np.nan, index=df.index, name="pred")
        groups = None if group is None else df[group]
        for train, test in self._folds(group, n_splits).split(X, y, groups):
            model = self._new_model(**self.params).fit(X.iloc[train], y.iloc[train])
            pred.iloc[test] = self._predict(model, X.iloc[test])
        return pred

    # Step 4
    def predict(self, df):
        """Probability of a 1 (classification) or the predicted value (regression), indexed like df."""
        return pd.Series(self._predict(self.model, self._X(df)), index=df.index, name="pred")

    def evaluate(self, df):
        """Score the model on df, next to a baseline that always predicts the training average."""
        df = self._labeled(df)
        y = df[self.target].astype(float)
        base = np.full(len(df), float(self.train_mean))
        return pd.DataFrame({"model": self._metrics(y, self.predict(df)), "baseline": self._metrics(y, base)})

    def calibration(self, df, bins=10):
        """Average prediction against average result, in equal-sized bins of the prediction."""
        df = self._labeled(df)
        out = pd.DataFrame({"pred": self.predict(df), "actual": df[self.target].astype(float)})
        out["bin"] = pd.qcut(out["pred"], bins, labels=False, duplicates="drop")
        return out.groupby("bin").agg(
            rows=("pred", "size"), pred=("pred", "mean"), actual=("actual", "mean")
        ).reset_index()

    def plot_calibration(self, df, width=0.2, ax=None, max_dot=350):
        """Predicted chance against how often it really happened. Returns the axes. Use held-out rows.

        width: size of each prediction bin. 0.2 gives 0-0.2, 0.2-0.4 and so on. Use a smaller width for rare
            events, whose predictions can all land in the first bin.
        max_dot: size of the dot for the bin with the most rows. Dot area is proportional to rows.
        On the dashed line, predictions match reality. Above it, they are too low. Below it, too high.
        """
        if self.task != "classification":
            raise ValueError("a calibration plot needs a classification model")
        df = self._labeled(df)
        n_bins = round(1 / width)
        d = pd.DataFrame({"pred": self.predict(df).astype(float), "actual": df[self.target].astype(float)})
        d["bin"] = np.floor(d["pred"] * n_bins).clip(upper=n_bins - 1)
        bins = d.groupby("bin").agg(rows=("pred", "size"), pred=("pred", "mean"), actual=("actual", "mean"))

        if ax is None:
            _, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
        ax.plot([0, 1], [0, 1], color="#666666", lw=1, ls="--")
        ax.scatter(
            bins["pred"], bins["actual"], s=max_dot * bins["rows"] / bins["rows"].max(),
            color="#257de0", edgecolor="white", lw=0.8, zorder=3, clip_on=False,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_aspect("equal")
        ax.set_xlabel("predicted chance")
        ax.set_ylabel("actual rate")
        ax.set_title(f"{self.target} ({len(d):,} rows)", loc="left", fontsize=10)
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        return ax

    # Step 5
    def importance(self, df, n_repeats=5, max_rows=50_000):
        """How much worse the score gets when each feature is shuffled, largest first.

        Works for any model. Use held-out rows. Around 0 means the model does not need the feature.
        The units are log loss, or RMSE for regression.
        """
        df = self._labeled(df)
        df = df.sample(min(max_rows, len(df)), random_state=self.random_state)
        result = permutation_importance(
            self.model, self._X(df), df[self.target], scoring=self._scoring(),
            n_repeats=n_repeats, random_state=self.random_state,
        )
        return pd.Series(result.importances_mean, index=self.features).sort_values(ascending=False)

    def shap_values(self, df, max_rows=None):
        """SHAP values for a sample of df, as a shap Explanation that any shap.plots function accepts.

        One value per row and feature: how far that feature moved that row's prediction from the average.
        The units are log odds for a boosted tree classifier, probability for a random forest or any
        non-tree classifier, and the target's own units for regression.
        max_rows: rows sampled. None means 5,000 for tree models and 200 for other models, which are much slower.
        """
        import shap  # imported here because it is slow to load and only needed for SHAP

        is_tree = shap.TreeExplainer.supports_model_with_masker(self.model, None)
        X = self._X(df)
        X = X.sample(min(max_rows or (5000 if is_tree else 200), len(X)), random_state=self.random_state)
        if is_tree:
            values = shap.TreeExplainer(self.model)(X)
            # Some classifiers return one set of values per class. Keep the ones for class 1.
            return values[:, :, 1] if values.values.ndim == 3 else values

        def predict(rows):
            return self._predict(self.model, pd.DataFrame(rows, columns=self.features))

        background = self._X(df).sample(min(100, len(df)), random_state=self.random_state)
        return shap.Explainer(predict, background, seed=self.random_state)(X)

    def plot_shap(self, df, max_rows=None, max_features=15):
        """SHAP summary plot: one dot per row, features ordered by average impact. Returns the axes.

        Dots right of 0 pushed the prediction up. Red dots are high values of the feature, blue are low.
        """
        import shap

        values = self.shap_values(df, max_rows)
        ax = shap.plots.beeswarm(values, max_display=max_features, show=False)
        ax.set_title(f"What drives {self.target}", loc="left")
        ax.set_xlabel("SHAP value (effect on the prediction)")
        return ax

    def partial_dependence(self, df, feature, grid_size=40, max_rows=2000):
        """Average prediction when every row is given the same value of `feature`, for a range of values.

        The range runs from the 1st to the 99th percentile, so outliers do not stretch it.
        """
        X = self._X(df)
        known = X[feature].dropna()
        grid = np.sort(known.unique())
        if len(grid) > grid_size:
            grid = np.linspace(known.quantile(0.01), known.quantile(0.99), grid_size)
        X = X.sample(min(max_rows, len(X)), random_state=self.random_state)
        rows = pd.concat([X] * len(grid), ignore_index=True)
        rows[feature] = np.repeat(grid, len(X))
        pred = np.asarray(self._predict(self.model, rows)).reshape(len(grid), len(X)).mean(axis=1)
        return pd.DataFrame({feature: grid, "pred": pred})

    def plot_pdp(self, df, features=None, n_cols=3, **kwargs):
        """Partial dependence plot for each feature, all on the same y scale. Returns the figure.

        features: one name or a list. None plots every feature.
        kwargs: grid_size and max_rows, passed to partial_dependence().
        The ticks along the bottom are the deciles of the feature. Trust the line less where they are
        far apart. It can also mislead when features are strongly related, like velocity and movement.
        """
        features = [features] if isinstance(features, str) else list(features or self.features)
        n_cols = min(n_cols, len(features))
        n_rows = -(-len(features) // n_cols)
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), sharey=True, squeeze=False, layout="constrained"
        )
        for ax, feature in zip(axes.flat, features):
            pdp = self.partial_dependence(df, feature, **kwargs)
            few = len(pdp) <= 10  # show the points when there are only a few values
            ax.plot(pdp[feature], pdp["pred"], color="#257de0", lw=2, marker="o" if few else None)
            deciles = self._X(df)[feature].quantile(np.arange(0.1, 1, 0.1))
            ax.plot(deciles, np.zeros(9), "|", color="#666666", ms=10, transform=ax.get_xaxis_transform())
            ax.set_xlabel(feature)
            ax.grid(axis="y", color="#e7e7e7")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes.flat[len(features):]:
            ax.set_visible(False)
        fig.supylabel(f"average predicted {self.target}")
        return fig

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

    def _X(self, df):
        return df[self.features].astype(float)

    def _labeled(self, df):
        return df.dropna(subset=[self.target])

    def _scoring(self):
        return "neg_log_loss" if self.task == "classification" else "neg_root_mean_squared_error"

    def _folds(self, group, n_splits):
        if group is not None:
            return GroupKFold(n_splits)
        return KFold(n_splits, shuffle=True, random_state=self.random_state)

    def _new_model(self, **params):
        if self.base_model is not None:
            return clone(self.base_model).set_params(**params)
        base = dict(tree_method="hist", device=self.device, random_state=self.random_state, n_jobs=-1)
        model = XGBClassifier if self.task == "classification" else XGBRegressor
        return model(**{**base, **params})

    def _predict(self, model, X):
        return model.predict_proba(X)[:, 1] if self.task == "classification" else model.predict(X)

    def _metrics(self, y, pred):
        if self.task == "classification":
            return {
                "log_loss": log_loss(y, pred, labels=[0, 1]),
                "brier": brier_score_loss(y, pred),
                "auc": roc_auc_score(y, pred) if y.nunique() == 2 else np.nan,
            }
        return {
            "rmse": root_mean_squared_error(y, pred),
            "mae": mean_absolute_error(y, pred),
            "r2": r2_score(y, pred),
        }
