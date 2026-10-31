"""Rules engine over ml/playbook.yaml: (top reasons, profile, priority) -> ranked suggestions with a reason.

The file is re-read whenever it changes on disk, so edits apply without retraining or restarting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PLAYBOOK_FILE = Path(__file__).with_name("playbook.yaml")
_cache: dict = {}


@dataclass(frozen=True)
class Reason:
    factor: str
    rank: int
    text: str


def load(path: Path = PLAYBOOK_FILE) -> dict:
    mtime = path.stat().st_mtime
    if _cache.get("key") != (path, mtime):
        pb = yaml.safe_load(path.read_text(encoding="utf-8"))
        unknown = {a for r in pb["rules"] + [pb["fallback"]] for a in r["suggest"]} - set(pb["actions"])
        if unknown:
            raise ValueError(f"playbook rules reference unknown actions: {sorted(unknown)}")
        _cache.update(key=(path, mtime), playbook=pb)
    return _cache["playbook"]


def recommend(reasons: list[Reason], profile: str | None, priority: str, profile_confidence: float = 1.0,
              playbook: dict | None = None) -> list[dict]:
    """Ranked suggestions: [{action, title, description, because, score}], at least one for any student."""
    pb = playbook or load()
    fields = {"profile": profile or "no profile", "priority": priority}
    best: dict[str, tuple[float, str]] = {}   # action -> (strongest single rule, its because-text)
    total: dict[str, float] = {}

    def add(actions, score, because):
        for i, a in enumerate(actions):
            s = score * (1 - 0.1 * i)       # earlier actions in a rule rank slightly higher
            total[a] = total.get(a, 0) + s
            if s > best.get(a, (0, ""))[0]:
                best[a] = (s, because)

    for rule in pb["rules"]:
        when = rule["when"]
        if "factor" in when:
            for r in reasons:
                if r.factor == when["factor"] and r.rank <= 3:
                    add(rule["suggest"], rule["weight"] * (4 - r.rank) / 3,
                        rule["because"].format(reason=r.text, **fields))
        elif "profile" in when and when["profile"] == profile:
            add(rule["suggest"], rule["weight"] * profile_confidence, rule["because"].format(reason="", **fields))
        elif "priority" in when and when["priority"] == priority:
            add(rule["suggest"], rule["weight"], rule["because"].format(reason="", **fields))
    if not total:
        add(pb["fallback"]["suggest"], 0.5, pb["fallback"]["because"].format(reason="", **fields))

    ranked = sorted(total, key=lambda a: (-total[a], a))[: pb["max_suggestions"]]
    return [{"action": a, "title": pb["actions"][a]["title"], "description": pb["actions"][a]["description"],
             "because": best[a][1], "score": round(total[a], 3)} for a in ranked]


def action_titles() -> dict[str, str]:
    return {k: v["title"] for k, v in load()["actions"].items()}
