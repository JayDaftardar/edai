"""Phase 4: risk prediction helpers and an end-to-end train -> predict smoke test."""

import joblib
import numpy as np
import pandas as pd
import psycopg
import pytest

from etl.generate_synthetic import Params, write_run
from etl.load_synthetic import load_batch
from features.build_features import FEATURES, build
from ml import evaluate as ev
from ml import predict as predict_mod
from ml import train_classifier as tc
from ml.data import load_dataset, split_by_student
from ml.train_regressor import train_regressor

# --- helpers --------------------------------------------------------------------


def toy(n_per_week=100, weeks=(1, 2), rate=0.2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for w in weeks:
        y = rng.random(n_per_week) < rate
        rows.append(pd.DataFrame({"week": w, "at_risk": y, "student_key": [f"s{i}" for i in range(n_per_week)]}))
    return pd.concat(rows, ignore_index=True)


def test_top_share_perfect_ranking():
    df = toy()
    rec, prec = ev.top_share(df, df["at_risk"].astype(float).to_numpy(), 0.10)
    n_pos = df.groupby("week")["at_risk"].sum()
    assert rec == pytest.approx(float(np.mean(10 / n_pos)))
    assert prec == 1.0


def test_ece_zero_when_calibrated():
    p = np.repeat([0.1, 0.5, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(k), np.zeros(1000 - k)] for k in (100, 500, 900)])
    assert ev.ece(y, p) == pytest.approx(0.0, abs=1e-9)


def test_split_by_student_has_no_overlap():
    df = toy(weeks=(1, 2, 3))
    a, b = split_by_student(df)
    assert not set(a["student_key"]) & set(b["student_key"])
    assert len(a) + len(b) == len(df)
    assert a.groupby("student_key").size().eq(3).all()  # all weeks of a student stay together


def test_no_demographics_in_model_inputs():
    assert not {"gender", "age_band", "disability", "deprivation_band", "commuter"} & set(FEATURES)


# --- end to end on the test database --------------------------------------------------


@pytest.fixture(scope="module")
def two_terms(test_db, tmp_path_factory):
    out = tmp_path_factory.mktemp("terms")
    for seed, term, start in [(5, "2030-T1", "2030-09-02"), (6, "2031-T1", "2031-09-01")]:
        run, _ = write_run(Params(students=300, seed=seed, term=term,
                                  start_date=pd.Timestamp(start).date()), out)
        assert load_batch(run, conninfo=test_db, report_dir=None)["status"] == "succeeded"
    with psycopg.connect(test_db) as conn:
        build(conn)
        conn.commit()
        return test_db, load_dataset(conn, ["2030-T1"]), load_dataset(conn, ["2031-T1"])


@pytest.mark.db
def test_train_calibrate_predict(two_terms, tmp_path, monkeypatch):
    conninfo, train, other = two_terms
    tune, cal = split_by_student(other)
    monkeypatch.setattr(tc, "GRID", {"max_depth": [3], "learning_rate": [0.1], "min_child_weight": [1]})
    model, params, grid = tc.train_xgb(train, tune, log=lambda *_: None)
    risk = tc.calibrate(model, params, cal)
    p = risk.prob(cal)
    assert ((p >= 0) & (p <= 1)).all()
    shares = pd.Series(risk.band(p)).value_counts(normalize=True)
    assert shares.get("High", 0) == pytest.approx(0.10, abs=0.05)
    assert risk.high_threshold > risk.medium_threshold
    assert ev.overall(cal, p)["roc_auc"] > 0.75  # it learned something real

    marks = train_regressor(train, tune)
    q = marks.predict(cal)
    assert (q[:, 0] <= q[:, 1]).all() and (q[:, 1] <= q[:, 2]).all()

    version = "test-v"
    (tmp_path / version).mkdir()
    joblib.dump(risk, tmp_path / version / "classifier.joblib")
    joblib.dump(marks, tmp_path / version / "regressor.joblib")
    monkeypatch.setattr(predict_mod, "ARTIFACTS", tmp_path)
    with psycopg.connect(conninfo) as conn:
        for _ in range(2):  # re-running replaces, doesn't duplicate
            out = predict_mod.predict(conn, version, ["2031-T1"], [4, 8])
        conn.commit()
        n, bands = conn.execute("SELECT count(*), array_agg(DISTINCT band) FROM ml.predictions"
                                " WHERE model_version = %s", [version]).fetchone()
        max_risk, max_protective, explained, n_reasons = conn.execute("""
            SELECT max(n) FILTER (WHERE direction = 'risk'), max(n) FILTER (WHERE direction = 'protective'),
                   count(DISTINCT prediction_id), sum(n)
            FROM (SELECT prediction_id, direction, count(*) AS n FROM ml.explanations
                  JOIN ml.predictions USING (prediction_id) WHERE model_version = %s GROUP BY 1, 2) x""",
                                                                      [version]).fetchone()
    n_enrolments = len(other) // 15  # load_dataset returns weeks 1-15
    assert n == len(out) == 2 * n_enrolments
    assert max_risk <= 3 and max_protective <= 2
    assert explained > 0.9 * n                          # nearly every prediction has reasons
    assert n_reasons == out.attrs["explanations"]       # re-run replaced, not duplicated (cascade)
    assert set(bands) <= {"High", "Medium", "Low"}
