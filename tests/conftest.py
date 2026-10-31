import joblib
import pandas as pd
import psycopg
import pytest
from fastapi.testclient import TestClient

from config import settings

TEST_DB = "learnpulse_test"
TERM, VERSION = "2032-T1", "api-test"   # term and model version used by the `seeded` fixture


@pytest.fixture(scope="module")
def test_db():
    """A freshly reset `learnpulse_test` database (one per test module). Skips if Postgres is unavailable."""
    if not settings.pg_superuser_password:
        pytest.skip("PG_SUPERUSER_PASSWORD not set")
    import tasks

    try:
        tasks.db_init(TEST_DB)
    except psycopg.OperationalError as e:
        pytest.skip(f"database unavailable: {e}")
    tasks.db_reset(TEST_DB)
    return settings.conninfo(dbname=TEST_DB)


@pytest.fixture(scope="module")
def seeded(test_db, tmp_path_factory):
    """API + dashboard fixture: one term loaded, features built, a quick model trained, predictions and
    explanations written, tokens issued. Yields (client, tokens, revoked_token, conninfo)."""
    from api.auth import issue
    from api.main import create_app
    from etl.generate_synthetic import Params, write_run
    from etl.load_synthetic import load_batch
    from features.build_features import build
    from ml import cluster_profiles as cp
    from ml import predict as predict_mod
    from ml import train_classifier as tc
    from ml.data import load_dataset, split_by_student
    from ml.explain import contributions
    from ml.train_regressor import train_regressor

    tmp = tmp_path_factory.mktemp("api")
    run, _ = write_run(Params(students=300, seed=8, term=TERM, start_date=pd.Timestamp("2032-09-06").date()), tmp)
    assert load_batch(run, conninfo=test_db, report_dir=None)["status"] == "succeeded"
    with psycopg.connect(test_db) as conn, pytest.MonkeyPatch.context() as mp:
        build(conn)
        conn.commit()
        train, cal = split_by_student(load_dataset(conn, [TERM]))
        mp.setattr(tc, "GRID", {"max_depth": [3], "learning_rate": [0.1], "min_child_weight": [1]})
        model, params, _ = tc.train_xgb(train, cal, log=lambda *_: None)
        (tmp / VERSION).mkdir()
        risk = tc.calibrate(model, params, cal)
        joblib.dump(risk, tmp / VERSION / "classifier.joblib")
        joblib.dump(train_regressor(train, cal), tmp / VERSION / "regressor.joblib")
        flagged = cp.flagged(risk, train, cp.MIN_WEEK)
        joblib.dump(cp.fit(cp.space(flagged, contributions(risk, flagged))), tmp / VERSION / "profiles.joblib")
        mp.setattr(predict_mod, "ARTIFACTS", tmp)
        predict_mod.predict(conn, VERSION, [TERM], list(range(1, 17)))
        tokens = {"teacher": issue(conn, "T001"), "teacher2": issue(conn, "T002"),
                  "advisor": issue(conn, "A001"), "admin": issue(conn, "ADM01")}
        revoked = issue(conn, "T003")
        conn.execute("UPDATE core.api_tokens SET revoked_at = now() WHERE teacher_id = 'T003'")
        conn.commit()
    app = create_app(test_db)
    app.state.test_artifacts = tmp  # model files for tests that re-run predictions
    with TestClient(app) as client:
        yield client, tokens, revoked, test_db
