"""Retention: predictions are short-lived; no lasting "risk status" is kept on a student.

Predictions (with their explanations and profiles, which cascade) are recomputed every week and are only a
working aid. This job removes
  * predictions for terms older than the newest N terms (default 2), and
  * predictions from superseded model versions (teacher feedback keeps its own copy of what was shown),
and, if asked, access-log rows older than a limit. Teacher feedback and logged actions are the teachers' records
and are not touched here. Fairness results are aggregates and are kept.

Dry run by default:
    python -m ml.retention                    # show what would be deleted
    python -m ml.retention --apply            # delete it
    python -m ml.retention --apply --keep-terms 1 --access-log-days 730
"""

from __future__ import annotations

import argparse

import psycopg

from config import settings

DEFAULT_KEEP_TERMS = 2


def plan(conn, keep_terms: int, current_version: str, access_log_days: int | None) -> dict:
    terms = [t for (t,) in conn.execute("SELECT term FROM core.terms ORDER BY start_date DESC")]
    expired = terms[keep_terms:]
    n_old_terms = conn.execute("SELECT count(*) FROM ml.predictions WHERE term = ANY(%s)", [expired]).fetchone()[0]
    n_old_versions = conn.execute("SELECT count(*) FROM ml.predictions WHERE model_version <> %s"
                                  " AND NOT (term = ANY(%s))", [current_version, expired]).fetchone()[0]
    n_access = 0
    if access_log_days:
        n_access = conn.execute("SELECT count(*) FROM audit.access_log WHERE at < now() - make_interval(days => %s)",
                                [access_log_days]).fetchone()[0]
    return {"expired_terms": expired, "old_term_predictions": n_old_terms, "old_version_predictions": n_old_versions,
            "access_log_rows": n_access}


def apply(conn, keep_terms: int, current_version: str, access_log_days: int | None) -> dict:
    p = plan(conn, keep_terms, current_version, access_log_days)
    conn.execute("DELETE FROM ml.predictions WHERE term = ANY(%s) OR model_version <> %s",
                 [p["expired_terms"], current_version])
    if access_log_days:
        conn.execute("DELETE FROM audit.access_log WHERE at < now() - make_interval(days => %s)", [access_log_days])
    return p


def main(argv=None) -> None:
    from ml.predict import latest_version

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-terms", type=int, default=DEFAULT_KEEP_TERMS, help="newest terms whose predictions stay")
    ap.add_argument("--access-log-days", type=int, help="also delete access-log rows older than this")
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    a = ap.parse_args(argv)
    version = latest_version()
    with psycopg.connect(settings.conninfo()) as conn:
        p = (apply if a.apply else plan)(conn, a.keep_terms, version, a.access_log_days)
        conn.commit()
    verb = "deleted" if a.apply else "would delete"
    print(f"current model {version}; keeping predictions for the newest {a.keep_terms} term(s)")
    print(f"{verb}: {p['old_term_predictions']:,} predictions from expired terms {p['expired_terms']}; "
          f"{p['old_version_predictions']:,} from superseded model versions; {p['access_log_rows']:,} access-log rows")
    if not a.apply:
        print("dry run: nothing changed (use --apply)")


if __name__ == "__main__":
    main()
