"""Term split config (ml/terms.yaml) and a helper to generate + load every term."""

from __future__ import annotations

from pathlib import Path

import psycopg
import yaml

from config import ROOT, settings

TERMS_FILE = Path(__file__).with_name("terms.yaml")


def load_terms() -> dict[str, dict]:
    return yaml.safe_load(TERMS_FILE.read_text(encoding="utf-8"))


def setup_terms(conninfo: str | None = None) -> None:
    """Generate and load each configured term that isn't in core.terms yet, then build features."""
    from etl import generate_synthetic
    from etl.load_synthetic import load_batch
    from features.build_features import build

    with psycopg.connect(conninfo or settings.conninfo()) as conn:
        loaded = {t for (t,) in conn.execute("SELECT term FROM core.terms")}
    new_terms = []
    for split, t in load_terms().items():
        if t["term"] in loaded:
            print(f"{split:<11} {t['term']}: already loaded")
            continue
        args = ["--seed", str(t["seed"]), "--term", t["term"], "--start-date", str(t["start_date"]),
                *t.get("args", [])]
        out = ROOT / "data" / "synthetic"
        generate_synthetic.main([*args, "--out", str(out)])
        run_dir = max((p.parent for p in out.glob(f"{t['term']}_seed{t['seed']}_*/manifest.json")),
                      key=lambda p: p.stat().st_mtime)
        r = load_batch(run_dir, conninfo=conninfo)
        print(f"{split:<11} {t['term']}: load {r['status']} ({r['report']})")
        if r["status"] != "succeeded":
            raise SystemExit(1)
        new_terms.append(t["term"])
    if new_terms:  # only the new terms: a full rebuild of every term takes minutes
        with psycopg.connect(conninfo or settings.conninfo()) as conn:
            df = build(conn, new_terms)
            conn.commit()
        print(f"features built: {len(df):,} rows for {new_terms}")
