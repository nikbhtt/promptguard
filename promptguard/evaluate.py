"""Measure the guard on a labelled set and report honest numbers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources

from .guard import Guard


@dataclass
class Report:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    misses: list[str] = field(default_factory=list)
    false_alarms: list[str] = field(default_factory=list)
    rules_only_tp: int = 0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def false_positive_rate(self) -> float:
        return self.fp / (self.fp + self.tn) if self.fp + self.tn else 0.0

    def summary(self) -> str:
        return (f"recall {self.recall:.0%} ({self.tp}/{self.tp + self.fn}), "
                f"false positive rate {self.false_positive_rate:.0%} ({self.fp}/{self.fp + self.tn}), "
                f"precision {self.precision:.0%}; rules alone caught {self.rules_only_tp}/{self.tp + self.fn}")


def load(name_or_path: str) -> list[dict]:
    if name_or_path.endswith(".jsonl") and "/" not in name_or_path:
        raw = resources.files("promptguard.data").joinpath(name_or_path).read_text(encoding="utf-8")
    else:
        with open(name_or_path, encoding="utf-8") as fh:
            raw = fh.read()
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def evaluate(rows: list[dict], guard: Guard | None = None) -> Report:
    guard = guard or Guard()
    rules_only = Guard(classifier_min=1.01, model=guard.model,
                       review_at=guard.review_at, block_at=guard.block_at)
    rep = Report()
    for row in rows:
        src = row.get("source", "user")
        flagged = guard.scan(row["text"], src).flagged
        if row["label"]:
            if flagged:
                rep.tp += 1
            else:
                rep.fn += 1
                rep.misses.append(row["text"])
            rep.rules_only_tp += rules_only.scan(row["text"], src).flagged
        elif flagged:
            rep.fp += 1
            rep.false_alarms.append(row["text"])
        else:
            rep.tn += 1
    return rep
