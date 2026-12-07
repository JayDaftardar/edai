"""Risk classifier: logistic baseline and calibrated XGBoost, with support-band thresholds."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.data import X, y

# Teacher capacity: roughly the top 10% of enrolments are High, the next 15% Medium.
HIGH_SHARE, MEDIUM_SHARE = 0.10, 0.15

GRID = {"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "min_child_weight": [1, 10]}
FIXED = {"n_estimators": 2000, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
         "eval_metric": "aucpr", "early_stopping_rounds": 50, "random_state": 0, "n_jobs": -1}


@dataclass
class RiskModel:
    """XGBoost scores -> isotonic-calibrated probability -> support band."""

    model: XGBClassifier
    calibrator: IsotonicRegression
    high_threshold: float
    medium_threshold: float
    params: dict
    features: list[str] | None = None   # None = every feature (models saved before Phase 9 have no attribute)

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X(df, self.features))[:, 1]

    def prob(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.raw(df))

    def band(self, prob: np.ndarray) -> np.ndarray:
        return np.select([prob >= self.high_threshold, prob >= self.medium_threshold], ["High", "Medium"], "Low")


def train_baseline(train: pd.DataFrame) -> Pipeline:
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LogisticRegression(max_iter=3000))
    return model.fit(X(train), y(train))


def train_xgb(train: pd.DataFrame, tune: pd.DataFrame, log=print, features: list[str] | None = None,
              grid: dict | None = None) -> tuple[XGBClassifier, dict, list[dict]]:
    """Small grid search; each candidate early-stops on the tuning set. Picks the best PR-AUC."""
    grid = grid or GRID
    pos = y(train).mean()
    results, best = [], None
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values, strict=True))
        m = XGBClassifier(**FIXED, **params, scale_pos_weight=(1 - pos) / pos)
        m.fit(X(train, features), y(train), eval_set=[(X(tune, features), y(tune))], verbose=False)
        ap = average_precision_score(y(tune), m.predict_proba(X(tune, features))[:, 1])
        results.append({**params, "best_iteration": int(m.best_iteration), "tune_pr_auc": round(float(ap), 4)})
        log(f"  {params} trees={m.best_iteration:<4} PR-AUC={ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, m, params | {"n_estimators": int(m.best_iteration) + 1})
    return best[1], best[2], results


def calibrate(model: XGBClassifier, params: dict, cal: pd.DataFrame,
              features: list[str] | None = None) -> RiskModel:
    """Isotonic calibration on held-out data, then band thresholds from the calibrated distribution."""
    raw = model.predict_proba(X(cal, features))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y(cal))
    p = iso.predict(raw)
    high = float(np.quantile(p, 1 - HIGH_SHARE))
    medium = float(np.quantile(p, 1 - HIGH_SHARE - MEDIUM_SHARE))
    return RiskModel(model, iso, high, medium, params, features)


def calibrate_baseline(model: Pipeline, cal: pd.DataFrame) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
        model.predict_proba(X(cal))[:, 1], y(cal))
