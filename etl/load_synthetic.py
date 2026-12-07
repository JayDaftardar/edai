"""Load a CSV batch into Postgres: CSV -> raw.* -> validate -> pseudonymise -> core.*

Works for synthetic runs and, with a different mapping file, for a real institution's export.

Usage:
    python -m etl.load_synthetic                                  # newest run in data/synthetic/
    python -m etl.load_synthetic data/synthetic/2026-T1_seed42_bias-off
    python -m etl.load_synthetic <export_dir> --mapping etl/mappings/my_college.yaml

Re-loading the same batch is idempotent: raw rows for the batch are replaced and core rows are
upserted, so nothing is duplicated (the report shows 0 inserted / 0 updated on a re-run).
Exit code 1 if the run has blocking issues; core is then left untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from config import ROOT, settings
from etl.validate import LOAD_ORDER, SPEC, Mapping, Validator, terms_from_mapping, validate

DEFAULT_MAPPING = ROOT / "etl" / "mappings" / "synthetic.yaml"
SYNTHETIC_DIR = ROOT / "data" / "synthetic"
REPORT_DIR = ROOT / "data" / "etl_reports"

# source table -> (target table, primary key). Student IDs become student_key on the way in.
TARGETS = {
    "teachers": ("core.teachers", ["teacher_id"]),
    "subjects": ("core.subjects", ["subject_id"]),
    "students": ("core.students", ["student_key"]),
    "sections": ("core.sections", ["section_id"]),
    "enrolments": ("core.enrolments", ["student_key", "section_id"]),
    "assignments": ("core.assignments", ["assignment_id"]),
    "attendance": ("core.attendance", ["student_key", "section_id", "class_date"]),
    "assessments": ("core.assessments", ["student_key", "section_id", "assessment_id"]),
    "submissions": ("core.submissions", ["student_key", "assignment_id"]),
    "activity": ("core.activity", ["student_key", "section_id", "activity_date"]),
    "outcomes": ("core.outcomes", ["student_key", "section_id"]),
    "demographics": ("restricted.demographics", ["student_key"]),
    "assessment_topics": ("core.assessment_topics", ["subject_id", "assessment_id"]),
}
# interventions are loaded separately (replace the batch's simulated rows); answer keys are loaded as-is
TRUTH_TARGETS = {
    "synthetic_truth": ("ml.synthetic_truth", ["student_key", "section_id"]),
    "intervention_truth": ("ml.intervention_truth", ["student_key", "section_id"]),
    "topic_truth": ("ml.topic_truth", ["student_key", "section_id", "topic"]),
}
DATE_COLS = {"class_date", "activity_date", "start_date", "action_date"}
TRUTH_INT_COLS = ["onset_week", "withdraw_week", "hard_week", "shock_week"]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_batch(source_dir: Path, mapping: Mapping, v: Validator) -> tuple[dict, dict]:
    """Read each mapped CSV as text, rename to canonical columns. Missing files/columns block."""
    frames, csv_rows = {}, {}
    for table in LOAD_ORDER:
        cfg = mapping.tables.get(table)
        path = source_dir / cfg["file"] if cfg else None
        if path is None or not path.exists():
            frames[table] = None
            if mapping.required(table):
                v.add(table, "missing_file", "blocking", None, f"required file not found: {path or table}")
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
        csv_rows[table] = len(df)
        colmap = mapping.columns(table)
        missing = [src for src in colmap.values() if src not in df.columns]
        if missing:
            v.add(table, "missing_column", "blocking", None, f"{path.name} lacks columns {missing}")
            frames[table] = None
            continue
        ignored = [c for c in df.columns if c not in colmap.values()]
        if ignored:
            v.add(table, "column_ignored", "info", None, f"unmapped columns ignored: {ignored}")
        df = df[list(colmap.values())].set_axis(list(colmap), axis=1)
        for col in SPEC[table]["columns"]:
            if col not in df.columns:
                df[col] = pd.Series(pd.NA, index=df.index, dtype="str")
        for col, recode in (cfg.get("values") or {}).items():
            df[col] = df[col].replace(recode)
        df.insert(0, "_row_num", np.arange(len(df)) + 2)  # line number in the file (header = 1)
        frames[table] = df[["_row_num", *SPEC[table]["columns"]]]
        if not len(df) and mapping.required(table):
            v.add(table, "empty_file", "blocking", None, f"{path.name} has no rows")
    return frames, csv_rows


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def _ident(name: str) -> sql.Composable:
    return sql.Identifier(*name.split("."))


def copy_frame(conn, table: str | sql.Composable, df: pd.DataFrame) -> None:
    """Bulk-load a frame with COPY (CSV; blank = NULL)."""
    out = df.copy()
    for c in out.columns:
        if c in DATE_COLS and pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    out.to_csv(buf, index=False, header=False, lineterminator="\n")
    cols = sql.SQL(", ").join(map(sql.Identifier, out.columns))
    target = _ident(table) if isinstance(table, str) else table
    stmt = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv)").format(target, cols)
    with conn.cursor().copy(stmt) as cp:
        cp.write(buf.getvalue())


def upsert(conn, target: str, pk: list[str], df: pd.DataFrame) -> dict[str, int]:
    """Insert or update rows by primary key; unchanged rows are not touched."""
    tmp = sql.Identifier("tmp_" + target.replace(".", "_"))
    conn.execute(sql.SQL("CREATE TEMP TABLE {} (LIKE {} INCLUDING DEFAULTS) ON COMMIT DROP")
                 .format(tmp, _ident(target)))
    copy_frame(conn, tmp, df)
    cols = list(df.columns)
    rest = [c for c in cols if c not in pk]
    col_sql = sql.SQL(", ").join(map(sql.Identifier, cols))
    pk_sql = sql.SQL(", ").join(map(sql.Identifier, pk))
    if rest:
        sets = sql.SQL(", ").join(sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(c)) for c in rest)
        old = sql.SQL(", ").join(sql.SQL("t.{}").format(sql.Identifier(c)) for c in rest)
        new = sql.SQL(", ").join(sql.SQL("EXCLUDED.{}").format(sql.Identifier(c)) for c in rest)
        action = sql.SQL("DO UPDATE SET {} WHERE ({}) IS DISTINCT FROM ({})").format(sets, old, new)
    else:
        action = sql.SQL("DO NOTHING")
    ins, upd = conn.execute(sql.SQL(
        "WITH up AS (INSERT INTO {t} AS t ({c}) SELECT {c} FROM {tmp} ON CONFLICT ({pk}) {action}"
        " RETURNING (xmax = 0) AS inserted)"
        " SELECT count(*) FILTER (WHERE inserted), count(*) FILTER (WHERE NOT inserted) FROM up"
    ).format(t=_ident(target), c=col_sql, tmp=tmp, pk=pk_sql, action=action)).fetchone()
    present = conn.execute(sql.SQL("SELECT count(*) FROM {} JOIN {} USING ({})")
                           .format(tmp, _ident(target), pk_sql)).fetchone()[0]
    return {"inserted": ins, "updated": upd, "in_core": present}


def pseudonymise(ids: pd.Series, salt: str) -> pd.Series:
    """Stable pseudonymous key: first 24 hex chars of HMAC-SHA256(salt, source_id)."""
    if not salt:
        raise RuntimeError("PSEUDONYM_SALT is not set (see .env.example)")
    key = salt.encode()
    mapping = {i: hmac.new(key, i.encode(), hashlib.sha256).hexdigest()[:24] for i in ids.dropna().unique()}
    return ids.map(mapping)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def land_raw(conn, batch_id: str, frames: dict) -> dict[str, int]:
    counts = {}
    for t, df in frames.items():
        if df is None:
            continue
        conn.execute(sql.SQL("DELETE FROM {} WHERE _batch_id = %s").format(_ident(f"raw.{t}")), [batch_id])
        copy_frame(conn, f"raw.{t}", df.assign(_batch_id=batch_id)[["_batch_id", *df.columns]])
        counts[t] = conn.execute(sql.SQL("SELECT count(*) FROM {} WHERE _batch_id = %s")
                                 .format(_ident(f"raw.{t}")), [batch_id]).fetchone()[0]
    return counts


def load_core(conn, clean: dict, terms: pd.DataFrame, truths: dict[str, pd.DataFrame] | None, salt: str) -> dict:
    out = {}
    ids = clean["students"]["student_id"]
    keys = pseudonymise(ids, salt)
    out["student_id_map"] = upsert(conn, "restricted.student_id_map", ["source_id"],
                                   pd.DataFrame({"source_id": ids, "student_key": keys}))
    out["terms"] = upsert(conn, "core.terms", ["term"], terms[["term", "start_date", "weeks"]])
    key_of = dict(zip(ids, keys, strict=True))

    for table, (target, pk) in TARGETS.items():
        df = clean.get(table)
        if df is None:
            continue
        df = df.drop(columns="_row_num")
        if "student_id" in df.columns:
            df = df.rename(columns={"student_id": "student_key"})
            df["student_key"] = df["student_key"].map(key_of)
        out[table] = upsert(conn, target, pk, df)

    iv = clean.get("interventions")
    if iv is not None:  # replace this batch's simulated actions so a reload never duplicates them
        df = iv.drop(columns="_row_num").rename(columns={"student_id": "student_key"})
        df["student_key"] = df["student_key"].map(key_of)
        conn.execute("DELETE FROM ml.interventions WHERE simulated AND section_id = ANY(%s)",
                     [list(clean["sections"]["section_id"])])
        copy_frame(conn, "ml.interventions", df.assign(simulated=True)[
            ["student_key", "section_id", "week", "action", "action_date", "teacher_id", "simulated"]])
        out["interventions"] = {"inserted": len(df), "updated": 0, "in_core": len(df)}

    enrolled = pd.MultiIndex.from_frame(clean["enrolments"][["student_id", "section_id"]]
                                        .assign(student_id=lambda d: d["student_id"].map(key_of)))
    for name, truth in (truths or {}).items():
        target, pk = TRUTH_TARGETS[name]
        truth = truth.rename(columns={"student_id": "student_key"})
        truth["student_key"] = truth["student_key"].map(key_of)
        truth = truth[pd.MultiIndex.from_frame(truth[["student_key", "section_id"]]).isin(enrolled)]
        for c in TRUTH_INT_COLS + ["week"]:
            if c in truth.columns:
                truth[c] = pd.to_numeric(truth[c]).astype("Int64")
        out[name] = upsert(conn, target, pk, truth)
    return out


def reconcile(csv_rows, raw_rows, clean, core, v: Validator) -> tuple[dict, list[str]]:
    rows, problems = {}, []
    for t in LOAD_ORDER:
        if t not in csv_rows:
            continue
        st = v.stats[t]
        r = {"csv": csv_rows[t], "raw": raw_rows.get(t, 0), "duplicates": st["duplicates"],
             "rejected": st["rejected"], "nulled": st["nulled"],
             "clean": len(clean[t]) if t in clean else 0}
        r.update(core.get(t, {}))
        rows[t] = r
        if r["raw"] != r["csv"]:
            problems.append(f"{t}: raw {r['raw']} != csv {r['csv']}")
        if r["clean"] != r["csv"] - r["duplicates"] - r["rejected"]:
            problems.append(f"{t}: clean {r['clean']} != csv - duplicates - rejected")
        if core and r.get("in_core") != r["clean"]:
            problems.append(f"{t}: in core {r.get('in_core')} != clean {r['clean']}")
    return rows, problems


def summarise(issues) -> dict:
    by_sev = Counter()
    by_rule = Counter()
    rows = Counter()
    for i in issues:
        by_sev[i.severity] += 1
        by_rule[(i.severity, i.table_name, i.rule)] += 1
        rows[(i.severity, i.table_name, i.rule)] += i.n_rows
    order = {"blocking": 0, "error": 1, "warning": 2, "info": 3}
    return {
        "by_severity": dict(by_sev),
        "by_rule": [{"severity": s, "table": t, "rule": r, "issues": by_rule[(s, t, r)], "rows": rows[(s, t, r)]}
                    for s, t, r in sorted(by_rule, key=lambda k: (order[k[0]], k[1], k[2]))],
    }


def load_batch(source_dir: Path, mapping_path: Path = DEFAULT_MAPPING, conninfo: str | None = None,
               report_dir: Path | None = REPORT_DIR) -> dict:
    source_dir = Path(source_dir)
    mapping = Mapping.load(mapping_path)
    manifest = source_dir / "manifest.json"
    batch_id = json.loads(manifest.read_text())["run_id"] if manifest.exists() else source_dir.name
    run_id = f"{batch_id}@{datetime.now(UTC):%Y%m%dT%H%M%S.%f}"[:-3]
    v = Validator(mapping, terms_from_mapping(mapping, source_dir))

    frames, csv_rows = read_batch(source_dir, mapping, v)
    truths = {name: pd.read_csv(source_dir / mapping.tables[name]["file"]) for name in TRUTH_TARGETS
              if name in mapping.tables and (source_dir / mapping.tables[name]["file"]).exists()}

    clean, core, raw_rows = {}, {}, {}
    with psycopg.connect(conninfo or settings.conninfo()) as conn:
        conn.execute("INSERT INTO audit.etl_runs (run_id, batch_id, source_dir, mapping, status)"
                     " VALUES (%s, %s, %s, %s, 'running')",
                     [run_id, batch_id, str(source_dir), mapping.name])
        conn.commit()
        raw_rows = land_raw(conn, batch_id, frames)
        conn.commit()

        if not v.blocking:
            clean = validate(frames, v)
        if not v.blocking:
            try:
                core = load_core(conn, clean, v.terms, truths, settings.pseudonym_salt)
                _, problems = reconcile(csv_rows, raw_rows, clean, core, v)
                for p in problems:
                    v.add("*", "reconciliation_failed", "blocking", None, p)
            except psycopg.Error as e:
                conn.rollback()
                v.add("*", "core_load_failed", "blocking", None, str(e).strip())
            if v.blocking:
                conn.rollback()
                core = {}
            else:
                conn.commit()

        status = "failed" if v.blocking else "succeeded"
        row_counts, _ = reconcile(csv_rows, raw_rows, clean, core, v)
        summary = summarise(v.issues)
        issues = pd.DataFrame([vars(i) for i in v.issues],
                              columns=["table_name", "rule", "severity", "row_ref", "detail", "n_rows"])
        copy_frame(conn, "audit.etl_issues", issues.assign(run_id=run_id))
        conn.execute("UPDATE audit.etl_runs SET status = %s, finished_at = now(), row_counts = %s,"
                     " issue_summary = %s WHERE run_id = %s",
                     [status, json.dumps(row_counts), json.dumps(summary), run_id])
        conn.commit()

    result = {"run_id": run_id, "batch_id": batch_id, "status": status, "row_counts": row_counts,
              "issue_summary": summary, "blocking": [vars(i) for i in v.blocking]}
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / (run_id.replace("@", "_").replace(":", "") + ".md")
        path.write_text(render_report(result, source_dir), encoding="utf-8")
        result["report"] = str(path)
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def render_report(r: dict, source_dir: Path) -> str:
    lines = [f"# ETL validation report: {r['run_id']}", "",
             f"- **Status:** {r['status']}", f"- **Batch:** {r['batch_id']}", f"- **Source:** `{source_dir}`",
             f"- **Issues:** {r['issue_summary']['by_severity'] or 'none'}", "",
             "## Row reconciliation", "",
             "| Table | CSV | Raw | Duplicates | Rejected | Nulled | Clean | Inserted | Updated | In core |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t, c in r["row_counts"].items():
        cells = [c.get(k, "") for k in ["csv", "raw", "duplicates", "rejected", "nulled", "clean",
                                          "inserted", "updated", "in_core"]]
        lines.append(f"| {t} | " + " | ".join(str(x) for x in cells) + " |")
    lines += ["", "## Issues by rule", "", "| Severity | Table | Rule | Issues | Rows |", "|---|---|---|---:|---:|"]
    for i in r["issue_summary"]["by_rule"]:
        lines.append(f"| {i['severity']} | {i['table']} | {i['rule']} | {i['issues']} | {i['rows']} |")
    if r["blocking"]:
        lines += ["", "## Blocking issues", ""] + [f"- **{b['table_name']}** `{b['rule']}`: {b['detail']}"
                                                  for b in r["blocking"]]
    lines += ["", f"Row-level detail: `SELECT * FROM audit.etl_issues WHERE run_id = '{r['run_id']}'`", ""]
    return "\n".join(lines)


def latest_run(base: Path = SYNTHETIC_DIR) -> Path:
    runs = sorted((p for p in base.glob("*/manifest.json")), key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f"no synthetic runs in {base}; run `python tasks.py generate` first")
    return runs[-1].parent


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", type=Path, help="batch directory (default: newest synthetic run)")
    ap.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    a = ap.parse_args(argv)
    r = load_batch(a.source or latest_run(), a.mapping)
    print(Path(r["report"]).read_text(encoding="utf-8"))
    print(f"report: {r['report']}")
    sys.exit(0 if r["status"] == "succeeded" else 1)


if __name__ == "__main__":
    main()
