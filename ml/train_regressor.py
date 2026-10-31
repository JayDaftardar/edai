"""Projected final mark with an 80% prediction interval (XGBoost multi-quantile regression)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ml.data import X

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = {"n_estimators": 2000, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.8,
          "colsample_bytree": 0.8, "tree_method": "hist", "early_stopping_rounds": 50, "random_state": 0,
          "n_jobs": -1}


@dataclass
class MarkModel:
    model: XGBRegressor

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """(n, 3) array: 10th percentile, median, 90th percentile, clipped to 0-100 and kept ordered."""
        q = np.sort(self.model.predict(X(df)), axis=1)
        return np.clip(q, 0, 100)


def completed(df: pd.DataFrame) -> pd.DataFrame:
    """Withdrawn enrolments have no final mark, so the regressor learns from completed ones."""
    return df[df["final_mark"].notna()]


def train_regressor(train: pd.DataFrame, tune: pd.DataFrame) -> MarkModel:
    tr, tu = completed(train), completed(tune)
    m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), **PARAMS)
    m.fit(X(tr), tr["final_mark"], eval_set=[(X(tu), tu["final_mark"])], verbose=False)
    return MarkModel(m)
