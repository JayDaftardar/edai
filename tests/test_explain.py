"""Phase 5: explanations."""

import re

import numpy as np
import pandas as pd
import pytest
import yaml
from xgboost import XGBClassifier

from features.build_features import FEATURES
from ml.explain import CAUSE_FACTORS, REASONS_FILE, ReasonConfig, contributions, explain, explanation_accuracy, render
from ml.train_classifier import RiskModel

PROTECTED_WORDS = r"gender|male|female|\bage\b|disab|depriv|income|commut|ethnic|religio|caste|nationality"
LABELLING_WORDS = r"at-risk|at risk|lazy|weak student|struggling student|failing student"


@pytest.fixture(scope="module")
def cfg():
    return ReasonConfig.load()


def frame(values: dict | None = None, n=1) -> pd.DataFrame:
    df = pd.DataFrame({f: np.full(n, 0.5) for f in FEATURES})
    for k, v in (values or {}).items():
        df[k] = v
    return df


def test_every_feature_in_exactly_one_factor_and_templated(cfg):
    raw = yaml.safe_load(REASONS_FILE.read_text(encoding="utf-8"))
    listed = [f for fac in raw["factors"].values() for f in fac["features"]]
    assert sorted(listed) == sorted(FEATURES)
    for factors in CAUSE_FACTORS.values():
        assert factors <= set(cfg.factors)


def test_no_demographic_or_labelling_language():
    text = REASONS_FILE.read_text(encoding="utf-8").lower()
    body = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(PROTECTED_WORDS, body), "reasons must never reference protected attributes"
    assert not re.search(LABELLING_WORDS, body), "reasons describe behaviour, never label the student"


@pytest.mark.parametrize("value", [0.0, 0.37, -0.42, 3.0, np.nan])
@pytest.mark.parametrize("direction", ["risk", "protective"])
def test_every_template_renders(cfg, value, direction):
    for fac, feats in cfg.factors.items():
        for f in feats:
            row = frame({f: value}).iloc[0].to_numpy(dtype=float)
            text = render(cfg, f, row, direction, cfg.labels[fac])
            assert text and "{" not in text and "nan" not in text.lower(), (f, text)


def test_explain_ranks_factors_and_hides_context(cfg):
    df = frame(n=2)
    contrib = np.zeros((2, len(FEATURES)))
    ix = {f: i for i, f in enumerate(FEATURES)}
    contrib[0, ix["att_rate_4w"]] = 1.0          # attendance raises risk most
    contrib[0, ix["consec_absences"]] = 0.3      # ... same factor: summed, not shown twice
    contrib[0, ix["n_late"]] = 0.4
    contrib[0, ix["week"]] = 5.0                 # context: never shown
    contrib[0, ix["score_mean"]] = -0.8          # protective
    contrib[0, ix["clicks_wk"]] = 0.01           # below min_abs_shap
    e = explain(df, contrib, cfg)
    risk = e[(e["row"] == 0) & (e["direction"] == "risk")]
    assert list(risk["factor"]) == ["attendance", "lateness"]
    assert risk.iloc[0]["feature"] == "att_rate_4w" and risk.iloc[0]["shap_value"] == pytest.approx(1.3)
    assert list(e[(e["row"] == 0) & (e["direction"] == "protective")]["factor"]) == ["score_level"]
    assert "context" not in set(e["factor"]) and not (e["row"] == 1).any()


def test_explain_respects_limits(cfg):
    rng = np.random.default_rng(0)
    contrib = rng.normal(0, 1, (50, len(FEATURES)))
    e = explain(frame(n=50), contrib, cfg)
    counts = e.groupby(["row", "direction"]).size().unstack(fill_value=0)
    assert counts["risk"].max() <= cfg.max_risk and counts["protective"].max() <= cfg.max_protective
    assert (e.loc[e["direction"] == "risk", "shap_value"] > cfg.min_abs_shap).all()


def test_shap_additivity_with_early_stopping():
    """Contributions must explain exactly the trees the model predicts with (best_iteration)."""
    rng = np.random.default_rng(1)
    Xd = pd.DataFrame(rng.normal(size=(600, len(FEATURES))), columns=FEATURES)
    yv = (Xd["score_mean"] + rng.normal(0, 1, 600) > 0).astype(int)
    m = XGBClassifier(n_estimators=300, early_stopping_rounds=5, max_depth=3, learning_rate=0.3)
    m.fit(Xd[:400], yv[:400], eval_set=[(Xd[400:], yv[400:])], verbose=False)
    assert m.best_iteration + 1 < m.get_booster().num_boosted_rounds()  # the case that bit us
    risk = RiskModel(m, None, 0.8, 0.3, {})
    contrib = contributions(risk, Xd)
    margin = m.predict(Xd, output_margin=True)
    bias = margin - contrib.sum(1)
    assert np.ptp(bias) < 1e-4  # contributions + constant bias = margin, for every row


def test_explanation_accuracy_metric():
    df = pd.DataFrame({"student_key": ["a", "a", "b"], "section_id": ["s", "s", "s"], "week": [5, 6, 6],
                       "at_risk": [True, True, True], "primary_cause": ["time_management"] * 2 + ["content"],
                       "onset_week": [4, 4, 3]})
    expl = pd.DataFrame({"row": [0, 1, 2], "direction": "risk", "rank": 1,
                         "factor": ["score_level", "lateness", "score_trend"]})
    acc = explanation_accuracy(df, np.array(["High", "Medium", "High"]), expl)
    assert acc["rows"] == 3 and acc["accuracy"] == pytest.approx(2 / 3)
    assert acc["first_flag_accuracy"] == pytest.approx(0.5)  # a's first flagged week was a miss


def test_blank_feature_is_not_a_reason_unless_blank_means_something(cfg):
    ix = {f: i for i, f in enumerate(FEATURES)}
    df = frame({"lateness_slope": np.nan, "score_mean": np.nan}, n=1)
    contrib = np.zeros((1, len(FEATURES)))
    contrib[0, ix["lateness_slope"]] = 0.9   # blank + no `missing` template: lateness voiced by n_late instead
    contrib[0, ix["n_late"]] = 0.1
    contrib[0, ix["score_mean"]] = 0.5       # blank, but "No marked assessments yet" is meaningful
    e = explain(df, contrib, cfg).set_index("factor")
    assert e.loc["lateness", "feature"] == "n_late"
    assert e.loc["score_level", "reason"] == "No marked assessments yet"
