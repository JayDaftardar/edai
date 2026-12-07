"""Data-quality rules: turn raw text rows into typed, clean frames and record every issue found.

Severities
    blocking  the run fails and nothing reaches core (missing file/column, too many bad rows)
    error     the row is rejected, or a bad value is set to NULL
    warning   the row is kept (or a duplicate resolved), but someone should know
    info      harmless normalisation (e.g. a date written as DD/MM/YYYY)

Nothing is dropped silently: every rejected, nulled or de-duplicated row produces an issue.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MAX_REJECT_RATE = 0.05          # more rejected rows than this in one table blocks the run
SUBMISSION_GRACE_DAYS = 28      # late work may arrive after the last teaching week
SAMPLE_REFS = 5                 # row refs quoted in aggregated issues

# Canonical columns per table; `key` identifies a row (used for duplicate detection).
SPEC: dict[str, dict] = {
    "teachers": {"columns": ["teacher_id", "name", "role"], "key": ["teacher_id"]},
    "students": {"columns": ["student_id", "cohort", "programme", "year"], "key": ["student_id"]},
    "subjects": {"columns": ["subject_id", "name", "department", "difficulty"], "key": ["subject_id"]},
    "sections": {"columns": ["section_id", "subject_id", "term", "teacher_id"], "key": ["section_id"]},
    "enrolments": {"columns": ["student_id", "section_id"], "key": ["student_id", "section_id"]},
    "attendance": {"columns": ["student_id", "section_id", "class_date", "present"],
                   "key": ["student_id", "section_id", "class_date"]},
    "assessments": {"columns": ["student_id", "section_id", "assessment_id", "week", "type", "score",
                                "max_score"], "key": ["student_id", "section_id", "assessment_id"]},
    "assignments": {"columns": ["assignment_id", "section_id", "due_at", "weight"], "key": ["assignment_id"]},
    "submissions": {"columns": ["student_id", "assignment_id", "submitted_at", "grade", "status"],
                    "key": ["student_id", "assignment_id"]},
    "activity": {"columns": ["student_id", "section_id", "activity_date", "clicks", "minutes"],
                 "key": ["student_id", "section_id", "activity_date"]},
    "outcomes": {"columns": ["student_id", "section_id", "final_mark", "result"],
                 "key": ["student_id", "section_id"], "required": False},  # absent mid-term
    "demographics": {"columns": ["student_id", "gender", "age_band", "disability", "deprivation_band",
                                 "commuter"], "key": ["student_id"], "required": False},
    # Phase 10, both optional: actions teachers took, and which topic each quiz covers
    "interventions": {"columns": ["student_id", "section_id", "week", "action", "action_date", "teacher_id"],
                      "key": ["student_id", "section_id", "week", "action"], "required": False},
    "assessment_topics": {"columns": ["subject_id", "assessment_id", "topic"], "key": ["subject_id", "assessment_id"],
                          "required": False},
}
LOAD_ORDER = list(SPEC)

ROLES = {"teacher", "advisor", "admin"}
ASSESSMENT_TYPES = {"quiz", "midterm", "final"}
SUBMISSION_STATUSES = {"on_time", "late", "missing"}
RESULTS = {"Distinction", "Pass", "Fail", "Withdrawn"}
BOOL_VALUES = {"true": True, "1": True, "yes": True, "y": True,
               "false": False, "0": False, "no": False, "n": False}


# ---------------------------------------------------------------------------
# Mapping config
# ---------------------------------------------------------------------------


@dataclass
class Mapping:
    name: str
    path: Path
    tz: timezone
    date_formats: list[str]
    timestamp_formats: list[str]
    present_values: dict[str, bool]
    terms: dict
    tables: dict[str, dict]

    @classmethod
    def load(cls, path: Path) -> Mapping:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        sign = -1 if cfg["timezone"].startswith("-") else 1
        hh, mm = cfg["timezone"].lstrip("+-").split(":")
        present = {v.lower(): True for v in cfg["present_values"]["true"]}
        present |= {v.lower(): False for v in cfg["present_values"]["false"]}
        return cls(name=cfg["name"], path=Path(path),
                   tz=timezone(sign * timedelta(hours=int(hh), minutes=int(mm))),
                   date_formats=cfg["date_formats"], timestamp_formats=cfg["timestamp_formats"],
                   present_values=present, terms=cfg["terms"], tables=cfg["tables"])

    def columns(self, table: str) -> dict[str, str]:
        """canonical column -> source column (identity when the mapping lists none)."""
        spec_cols = SPEC[table]["columns"] if table in SPEC else []
        return self.tables[table].get("columns") or {c: c for c in spec_cols}

    def required(self, table: str) -> bool:
        return self.tables.get(table, {}).get("required", SPEC.get(table, {}).get("required", True))


# ---------------------------------------------------------------------------
# Issue collection
# ---------------------------------------------------------------------------


@dataclass
class Issue:
    table_name: str
    rule: str
    severity: str
    row_ref: str | None
    detail: str
    n_rows: int = 1


@dataclass
class Validator:
    mapping: Mapping
    terms: pd.DataFrame   # term, start_date (Timestamp), weeks
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    sections: pd.DataFrame | None = None   # clean section_id -> term, set once sections are validated

    # --- recording -------------------------------------------------------------

    def add(self, table, rule, severity, row_ref=None, detail="", n_rows=1):
        self.issues.append(Issue(table, rule, severity, row_ref, detail, int(n_rows)))

    def flag(self, table, df, mask, rule, severity, detail, aggregate=False):
        """Record an issue for each masked row (or one aggregated issue). Returns the count.

        `detail` is a string, a Series aligned with `df`, or a callable taking the flagged rows.
        """
        mask = np.asarray(mask, dtype=bool)
        n = int(mask.sum())
        if not n:
            return 0
        lines = df["_row_num"].to_numpy()[mask]
        if callable(detail):  # built only for the flagged rows
            detail = detail(df[mask]).reindex(df.index)
        if aggregate:
            refs = ", ".join(f"line {x}" for x in lines[:SAMPLE_REFS])
            self.add(table, rule, severity, None, f"{detail} ({n} rows; e.g. {refs})", n)
        else:
            details = detail.to_numpy()[mask] if isinstance(detail, pd.Series) else [detail] * n
            self.issues.extend(Issue(table, rule, severity, f"line {ln}", str(d))
                               for ln, d in zip(lines, details, strict=True))
        return n

    def reject(self, table, df, mask, rule, detail) -> pd.DataFrame:
        n = self.flag(table, df, mask, rule, "error", detail)
        self.stats[table]["rejected"] += n
        return df[~np.asarray(mask, dtype=bool)] if n else df

    def null_out(self, table, df, mask, col, rule, detail, severity="error") -> pd.DataFrame:
        n = self.flag(table, df, mask, rule, severity, detail)
        if n:
            df = df.copy()
            df.loc[np.asarray(mask, dtype=bool), col] = pd.NA
            self.stats[table]["nulled"] += n
        return df

    @property
    def blocking(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "blocking"]

    # --- parsing helpers ---------------------------------------------------------

    def require(self, table, df, cols):
        """Reject rows with a blank required value."""
        for c in cols:
            df = self.reject(table, df, df[c].isna(), "missing_value", f"{c} is blank")
        return df

    def dates(self, table, df, col):
        s = df[col].str.strip()
        out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[us]")
        alt = pd.Series(False, index=df.index)
        for i, fmt in enumerate(self.mapping.date_formats):
            todo = out.isna() & s.notna()
            parsed = pd.to_datetime(s[todo], format=fmt, errors="coerce")
            out[todo] = parsed
            if i:
                alt[todo] = parsed.notna()
        self.flag(table, df, alt, "date_format_normalised", "info",
                  f"{col} not in primary format {self.mapping.date_formats[0]}", aggregate=True)
        df = df.assign(**{col: out})
        return self.reject(table, df, out.isna() & s.notna(), "unparseable_date",
                           f"{col} could not be parsed: " + s.fillna(""))

    def timestamps(self, table, df, col):
        s = df[col].str.strip()
        out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[us, UTC]")
        alt = pd.Series(False, index=df.index)
        for i, fmt in enumerate(self.mapping.timestamp_formats):
            todo = out.isna() & s.notna()
            if not todo.any():
                break
            parsed = pd.to_datetime(s[todo], format=fmt, errors="coerce")
            if parsed.dt.tz is None:   # no offset in the source: assume the institution's zone
                parsed = parsed.dt.tz_localize(self.mapping.tz)
            out[todo] = parsed.dt.tz_convert("UTC")
            if i:
                alt[todo] = parsed.notna()
        self.flag(table, df, alt, "timestamp_format_normalised", "info",
                  f"{col} not in primary format; local time zone {self.mapping.tz} assumed", aggregate=True)
        df = df.assign(**{col: out})
        return self.reject(table, df, out.isna() & s.notna(), "unparseable_timestamp",
                           f"{col} could not be parsed: " + s.fillna(""))

    def numbers(self, table, df, cols, integer=False):
        for c in cols:
            raw = df[c]
            num = pd.to_numeric(raw.str.strip(), errors="coerce")
            bad = num.isna() & raw.notna()
            if integer:
                bad |= num.notna() & (num != np.round(num))
            df = df.assign(**{c: num})
            df = self.reject(table, df, bad, "not_a_number", f"{c} is not a valid number: " + raw.fillna(""))
            if integer:
                df = df.assign(**{c: df[c].astype("Int64")})
        return df

    def booleans(self, table, df, col, values=None):
        values = values or BOOL_VALUES
        s = df[col].str.strip().str.lower()
        out = s.map(values).astype("boolean")
        df = df.assign(**{col: out})
        return self.null_out(table, df, out.isna() & s.notna(), col, "unrecognised_value",
                             f"{col} value not recognised: " + s.fillna(""))

    def choices(self, table, df, col, allowed):
        bad = df[col].notna() & ~df[col].isin(allowed)
        return self.reject(table, df, bad, "invalid_category",
                           f"{col} must be one of {sorted(allowed)}, got " + df[col].fillna(""))

    def exists(self, table, df, cols, valid: pd.DataFrame | pd.Index, rule="orphan_row"):
        """Reject rows whose foreign key is not in `valid`."""
        if isinstance(valid, pd.DataFrame):
            ok = pd.MultiIndex.from_frame(df[cols]).isin(pd.MultiIndex.from_frame(valid[cols]))
        else:
            ok = df[cols[0]].isin(valid)
        label = ", ".join(cols)
        def detail(bad):
            text = bad[cols[0]].astype(str)
            for c in cols[1:]:
                text = text + " / " + bad[c].astype(str)
            return f"no matching {label}: " + text

        return self.reject(table, df, ~ok, rule, detail)

    def dedupe(self, table, df, null_on_conflict: str | None = None):
        """Drop exact duplicates; resolve rows that share a key but disagree."""
        cols, key = SPEC[table]["columns"], SPEC[table]["key"]
        exact = df.duplicated(cols, keep="first")
        if exact.any():
            first = df.groupby(cols, dropna=False, sort=False)["_row_num"].transform("first")
            self.flag(table, df, exact, "duplicate_row", "warning",
                      "exact duplicate of line " + first.astype(str))
            self.stats[table]["duplicates"] += int(exact.sum())
            df = df[~exact]

        clash = df.duplicated(key, keep=False)
        if clash.any():
            first = df.groupby(key, sort=False)["_row_num"].transform("first")
            extra = clash & df.duplicated(key, keep="first")
            how = f"kept line with {null_on_conflict} set to NULL" if null_on_conflict else "kept first line"
            self.flag(table, df, extra, "conflicting_duplicate", "warning",
                      f"same {'/'.join(key)} as line " + first.astype(str) + f" with different values; {how}")
            self.stats[table]["duplicates"] += int(extra.sum())
            if null_on_conflict:
                df = df.copy()
                df.loc[clash & ~extra, null_on_conflict] = pd.NA
            df = df[~extra]
        return df

    def window(self, df, section_col="section_id"):
        """Per-row term start/end (exclusive) via the row's section."""
        t = self.terms.assign(end=self.terms["start_date"] + pd.to_timedelta(self.terms["weeks"] * 7, "D"))
        sec = self.sections.merge(t, on="term", how="left").set_index("section_id")
        return df[section_col].map(sec["start_date"]), df[section_col].map(sec["end"])


# ---------------------------------------------------------------------------
# Table rules
# ---------------------------------------------------------------------------


def validate(frames: dict[str, pd.DataFrame], v: Validator) -> dict[str, pd.DataFrame]:
    """Validate and clean all tables in load order. `frames` hold text columns plus `_row_num`."""
    c: dict[str, pd.DataFrame] = {}
    get = frames.get

    df = v.require("teachers", get("teachers"), ["teacher_id", "name", "role"])
    df = v.choices("teachers", df.assign(role=df["role"].str.strip().str.lower()), "role", ROLES)
    c["teachers"] = v.dedupe("teachers", df)

    df = v.require("subjects", get("subjects"), ["subject_id", "name", "department", "difficulty"])
    c["subjects"] = v.dedupe("subjects", v.numbers("subjects", df, ["difficulty"]))

    df = v.require("students", get("students"), ["student_id", "cohort", "programme", "year"])
    df = v.numbers("students", df, ["year"], integer=True)
    df = v.reject("students", df, ~df["year"].between(1, 6), "out_of_range", "year must be 1-6")
    c["students"] = v.dedupe("students", df)

    df = v.require("sections", get("sections"), SPEC["sections"]["columns"])
    df = v.exists("sections", df, ["subject_id"], c["subjects"]["subject_id"])
    df = v.exists("sections", df, ["teacher_id"], c["teachers"]["teacher_id"])
    df = v.exists("sections", df, ["term"], v.terms["term"], rule="unknown_term")
    c["sections"] = v.dedupe("sections", df)
    v.sections = c["sections"][["section_id", "term"]]

    df = v.require("enrolments", get("enrolments"), ["student_id", "section_id"])
    df = v.exists("enrolments", df, ["student_id"], c["students"]["student_id"])
    df = v.exists("enrolments", df, ["section_id"], c["sections"]["section_id"])
    c["enrolments"] = v.dedupe("enrolments", df)
    enrol = c["enrolments"]

    # assignments
    df = v.require("assignments", get("assignments"), SPEC["assignments"]["columns"])
    df = v.exists("assignments", df, ["section_id"], c["sections"]["section_id"])
    df = v.timestamps("assignments", df, "due_at")
    df = v.numbers("assignments", df, ["weight"])
    df = v.reject("assignments", df, ~df["weight"].between(0, 1), "out_of_range", "weight must be 0-1")
    start, end = v.window(df)
    v.flag("assignments", df, (df["due_at"].dt.tz_convert(v.mapping.tz).dt.tz_localize(None) < start)
           | (df["due_at"].dt.tz_convert(v.mapping.tz).dt.tz_localize(None) >= end),
           "date_outside_term", "warning", "due date outside the section's term")
    c["assignments"] = v.dedupe("assignments", df)

    # attendance
    t = "attendance"
    df = v.require(t, get(t), ["student_id", "section_id", "class_date"])
    df = v.dates(t, df, "class_date")
    present = df["present"].str.strip().str.lower()
    v.flag(t, df, present.isna(), "value_not_recorded", "warning", "present is blank; kept as NULL (not absent)")
    df = v.booleans(t, df, "present", v.mapping.present_values)
    start, end = v.window(df)
    df = v.reject(t, df, (df["class_date"] < start) | (df["class_date"] >= end), "date_outside_term",
                  "class_date outside the section's term")
    df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
    c[t] = v.dedupe(t, df, null_on_conflict="present")

    # assessments
    t = "assessments"
    df = v.require(t, get(t), ["student_id", "section_id", "assessment_id", "week", "type", "max_score"])
    df = v.numbers(t, df, ["week"], integer=True)
    df = v.numbers(t, df, ["score", "max_score"])
    blank = df["score"].isna()  # blank in the source, as opposed to nulled below
    df = v.choices(t, df.assign(type=df["type"].str.strip().str.lower()), "type", ASSESSMENT_TYPES)
    df = v.reject(t, df, ~(df["max_score"] > 0), "out_of_range", "max_score must be > 0")
    weeks = df["section_id"].map(v.sections.merge(v.terms, on="term").set_index("section_id")["weeks"])
    df = v.reject(t, df, ~df["week"].between(1, weeks), "week_outside_term", "week outside the term")
    bad = (df["score"] < 0) | (df["score"] > df["max_score"])
    df = v.null_out(t, df, bad, "score", "score_out_of_range",
                    "score " + df["score"].astype(str) + " outside [0, " + df["max_score"].astype(str) + "]; set NULL")
    df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
    df = v.dedupe(t, df)
    blank = blank.reindex(df.index)
    whole = blank.groupby([df["section_id"], df["assessment_id"]]).transform("all")
    for (sec, aid), g in df[blank & whole].groupby(["section_id", "assessment_id"]):
        v.add(t, "marks_missing_for_assessment", "warning", f"section {sec} / {aid}",
              f"all {len(g)} marks blank for {aid} in {sec}; kept as NULL", len(g))
    v.flag(t, df, blank & ~whole, "value_not_recorded", "warning", "score is blank; kept as NULL", aggregate=True)
    c[t] = df

    # submissions
    t = "submissions"
    df = v.require(t, get(t), ["student_id", "assignment_id", "status"])
    df = v.timestamps(t, df, "submitted_at")
    df = v.numbers(t, df, ["grade"])
    df = v.null_out(t, df, (df["grade"] < 0) | (df["grade"] > 100), "grade", "out_of_range",
                    "grade outside [0, 100]; set NULL")
    df = v.choices(t, df.assign(status=df["status"].str.strip().str.lower()), "status", SUBMISSION_STATUSES)
    df = v.exists(t, df, ["assignment_id"], c["assignments"]["assignment_id"])
    asg = c["assignments"].set_index("assignment_id")
    df = df.assign(section_id=df["assignment_id"].map(asg["section_id"]))
    df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
    due = df["assignment_id"].map(asg["due_at"])
    ts, st = df["submitted_at"], df["status"]
    inconsistent = ((st == "missing") & ts.notna()) | ((st != "missing") & ts.isna()) \
        | ((st == "late") & (ts <= due)) | ((st == "on_time") & (ts > due))
    v.flag(t, df, inconsistent, "status_inconsistent", "warning",
           "status " + st + " does not match submitted_at vs due_at")
    start, end = v.window(df)
    local = ts.dt.tz_convert(v.mapping.tz).dt.tz_localize(None)
    v.flag(t, df, (local < start - pd.Timedelta(days=7)) | (local >= end + pd.Timedelta(days=SUBMISSION_GRACE_DAYS)),
           "date_outside_term", "warning", "submitted_at far outside the term")
    c[t] = v.dedupe(t, df.drop(columns="section_id"))

    # activity
    t = "activity"
    df = v.require(t, get(t), ["student_id", "section_id", "activity_date", "clicks", "minutes"])
    df = v.dates(t, df, "activity_date")
    df = v.numbers(t, df, ["clicks", "minutes"], integer=True)
    df = v.reject(t, df, (df["clicks"] < 0) | (df["minutes"] < 0), "out_of_range", "clicks/minutes negative")
    start, end = v.window(df)
    df = v.reject(t, df, (df["activity_date"] < start) | (df["activity_date"] >= end), "date_outside_term",
                  "activity_date outside the section's term")
    df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
    c[t] = v.dedupe(t, df)

    # outcomes (optional for mid-term exports)
    t = "outcomes"
    if get(t) is not None:
        df = v.require(t, get(t), ["student_id", "section_id", "result"])
        df = v.numbers(t, df, ["final_mark"])
        df = v.null_out(t, df, (df["final_mark"] < 0) | (df["final_mark"] > 100), "final_mark", "out_of_range",
                        "final_mark outside [0, 100]; set NULL")
        df = v.choices(t, df.assign(result=df["result"].str.strip().str.title()), "result", RESULTS)
        v.flag(t, df, (df["result"] == "Withdrawn") & df["final_mark"].notna(), "status_inconsistent",
               "warning", "Withdrawn but has a final mark")
        df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
        c[t] = v.dedupe(t, df)

    # demographics (optional, restricted)
    t = "demographics"
    if get(t) is not None:
        df = v.require(t, get(t), ["student_id"])
        for col in ["disability", "commuter"]:
            df = v.booleans(t, df, col)
        df = v.numbers(t, df, ["deprivation_band"], integer=True)
        df = v.null_out(t, df, ~df["deprivation_band"].between(1, 5) & df["deprivation_band"].notna(),
                        "deprivation_band", "out_of_range", "deprivation_band must be 1-5; set NULL")
        df = v.exists(t, df, ["student_id"], c["students"]["student_id"])
        c[t] = v.dedupe(t, df)

    t = "interventions"
    if get(t) is not None:
        df = v.require(t, get(t), SPEC[t]["columns"])
        df = v.numbers(t, df, ["week"], integer=True)
        df = v.reject(t, df, ~df["week"].between(1, 52), "out_of_range", "week must be 1-52")
        df = v.dates(t, df, "action_date")
        df = v.exists(t, df, ["student_id", "section_id"], enrol, rule="not_enrolled")
        df = v.exists(t, df, ["teacher_id"], c["teachers"]["teacher_id"])
        c[t] = v.dedupe(t, df)

    t = "assessment_topics"
    if get(t) is not None:
        df = v.require(t, get(t), SPEC[t]["columns"])
        df = v.exists(t, df, ["subject_id"], c["subjects"]["subject_id"])
        c[t] = v.dedupe(t, df)

    check_coverage(c, v)
    for table, df in frames.items():
        if df is not None and len(df) and v.stats[table]["rejected"] / len(df) > MAX_REJECT_RATE:
            v.add(table, "reject_rate_exceeded", "blocking", None,
                  f"{v.stats[table]['rejected']} of {len(df)} rows rejected (> {MAX_REJECT_RATE:.0%})")
    return c


def check_coverage(c: dict[str, pd.DataFrame], v: Validator) -> None:
    """Flag section-weeks with no attendance or activity records at all (e.g. a missing upload)."""
    secs = v.sections.merge(v.terms, on="term")
    grid = secs.loc[secs.index.repeat(secs["weeks"])].assign(
        week=lambda d: d.groupby("section_id").cumcount() + 1)[["section_id", "week", "start_date"]]
    for t, col in [("attendance", "class_date"), ("activity", "activity_date")]:
        df = c.get(t)
        if df is None:
            continue
        start = df["section_id"].map(secs.set_index("section_id")["start_date"])
        seen = pd.DataFrame({"section_id": df["section_id"],
                             "week": (df[col] - start).dt.days // 7 + 1}).drop_duplicates()
        gaps = grid.merge(seen, how="left", indicator=True).query("_merge == 'left_only'")
        for r in gaps.itertuples():
            v.add(t, "section_week_no_records", "warning", f"section {r.section_id} / week {r.week}",
                  f"no {t} records for {r.section_id} in week {r.week}")


def terms_from_mapping(mapping: Mapping, source_dir: Path) -> pd.DataFrame:
    cfg = mapping.terms
    if cfg.get("from_manifest"):
        import json
        params = json.loads((source_dir / "manifest.json").read_text())["params"]
        rows = [{"term": params["term"], "start_date": params["start_date"], "weeks": cfg["weeks"]}]
    else:
        rows = cfg["list"]
    df = pd.DataFrame(rows)
    df["start_date"] = pd.to_datetime(df["start_date"]).astype("datetime64[us]")
    for d in df["start_date"]:
        if d.weekday() != 0:
            raise ValueError(f"term start {d.date()} is not a Monday")
    df["weeks"] = df["weeks"].astype(int)
    return df

