"""Seasonal-naive baselines and the direct multi-horizon LightGBM forecaster.

All models consume the (issue, step) feature table of :mod:`moroccan_energy.features`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import LEVEL_COLS, scenario_columns

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Baselines (columns already built by features.build_feature_table)
# --------------------------------------------------------------------------- #
BASELINES = {
    "snaive_24": "same_hour_last",  # same clock hour on the latest available day (24 h for steps 1-24, 48 h for 25-48)
    "snaive_168": "lag_168",  # same clock hour one week earlier
    "snaive_mean7": "same_hour_mean7",  # mean of the same clock hour over the 7 latest available days
}


def baseline_forecast(table: pd.DataFrame, name: str) -> pd.Series:
    """Point forecast of a named baseline for every row of ``table``."""
    if name not in BASELINES:
        raise ValueError(f"Unknown baseline {name!r}; expected one of {list(BASELINES)}")
    return table[BASELINES[name]].rename(name)


# --------------------------------------------------------------------------- #
# LightGBM
# --------------------------------------------------------------------------- #
DEFAULT_PARAMS: dict = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_estimators": 400,
}


@dataclass
class LGBMConfig:
    """Everything that defines one LightGBM variant (so that it can be logged and compared)."""

    scenario: str = "S0"  # 'S0' calendar+history, 'S1' + weather up to t-1h, 'S2' oracle weather (not deployable)
    use_ramadan: bool = True
    relative_target: bool = True  # model y / scale (scale = mean of the last 168 h) instead of y
    objective: str = "regression"  # 'regression' (L2), 'regression_l1', 'huber'
    train_stride: int = 3  # use every k-th issue hour as a training issue (k must divide 24)
    seed: int = 42
    n_jobs: int = 8
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))

    def name(self) -> str:
        rel = "rel" if self.relative_target else "raw"
        ram = "" if self.use_ramadan else "-noRam"
        return f"lgbm_{self.scenario}_{rel}_{self.objective}{ram}"


def _design(table: pd.DataFrame, cols: list[str], relative: bool) -> pd.DataFrame:
    """Feature matrix; in relative mode every level feature is divided by the 168-h mean (``scale``)."""
    X = table[cols].copy()
    if relative:
        for c in LEVEL_COLS:
            if c in X:
                X[c] = table[c] / table["scale"]
        if "mean_168" in X:
            X = X.drop(columns="mean_168")  # becomes identically 1
    return X


class LGBMDirect:
    """Direct multi-horizon LightGBM for ONE zone: one model, the step ``h`` is a feature.

    ``fit`` expects rows that are already purged (every target strictly before the refit time).
    ``quantiles`` adds one quantile-regression model per level for native prediction intervals.
    """

    def __init__(self, config: LGBMConfig, quantiles: tuple[float, ...] = ()):
        self.config = config
        self.quantiles = tuple(quantiles)
        self.cols = scenario_columns(config.scenario, config.use_ramadan)
        self.models: dict[str, lgb.LGBMRegressor] = {}

    def _make(self, objective: str, alpha: float | None = None) -> lgb.LGBMRegressor:
        c = self.config
        kw = dict(c.params)
        if alpha is not None:
            kw.update(objective="quantile", alpha=alpha)
        else:
            kw.update(objective=objective)
        return lgb.LGBMRegressor(random_state=c.seed, n_jobs=c.n_jobs, deterministic=True, force_row_wise=True,
                                 verbosity=-1, **kw)

    def _target(self, table: pd.DataFrame) -> np.ndarray:
        y = table["y"].to_numpy()
        return y / table["scale"].to_numpy() if self.config.relative_target else y

    def fit(self, train: pd.DataFrame) -> "LGBMDirect":
        stride = self.config.train_stride
        if 24 % stride:
            raise ValueError("train_stride must divide 24")
        train = train[train["issue_pos"] % stride == 0]
        train = train.dropna(subset=["y", "scale"])
        if len(train) < 1000:
            raise ValueError(f"Too few training rows: {len(train)}")
        X = _design(train, self.cols, self.config.relative_target)
        y = self._target(train)
        self.models["point"] = self._make(self.config.objective).fit(X, y)
        for a in self.quantiles:
            self.models[f"q{a}"] = self._make("quantile", alpha=a).fit(X, y)
        self.n_train_rows_ = len(train)
        return self

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        X = _design(table, self.cols, self.config.relative_target)
        mult = table["scale"].to_numpy() if self.config.relative_target else 1.0
        out = {name: m.predict(X) * mult for name, m in self.models.items()}
        res = pd.DataFrame(out, index=table.index)
        if self.quantiles:  # enforce non-crossing quantiles
            qcols = [f"q{a}" for a in sorted(self.quantiles)]
            res[qcols] = np.sort(res[qcols].to_numpy(), axis=1)
        return res

    def feature_importance(self, kind: str = "gain") -> pd.Series:
        m = self.models["point"]
        names = m.booster_.feature_name()
        return pd.Series(m.booster_.feature_importance(importance_type=kind), index=names).sort_values(ascending=False)
