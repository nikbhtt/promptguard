"""A small, explainable text classifier for paraphrased injections.

Multinomial naive Bayes over word unigrams and bigrams, written in plain
Python so the whole model can be read and audited in one file. It is
trained on the bundled labelled set (data/train.jsonl) in well under a
second, and `explain()` returns the n-grams that pushed the score up.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from importlib import resources
from typing import Iterable

TOKEN = re.compile(r"[a-z][a-z']+")
STOP = frozenset("a an the and or of to in on for is are be it this that with as at by".split())


def features(text: str) -> list[str]:
    words = [w for w in TOKEN.findall(text.lower()) if w not in STOP]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def load_jsonl(name: str) -> list[tuple[str, int]]:
    raw = resources.files("promptguard.data").joinpath(name).read_text(encoding="utf-8")
    return [(r["text"], int(r["label"])) for r in map(json.loads, raw.splitlines()) if r]


@dataclass
class NaiveBayes:
    alpha: float = 1.0
    counts: dict[int, Counter] = field(default_factory=lambda: {0: Counter(), 1: Counter()})
    docs: Counter = field(default_factory=Counter)
    vocab: set[str] = field(default_factory=set)

    def fit(self, rows: Iterable[tuple[str, int]]) -> "NaiveBayes":
        for text, label in rows:
            feats = features(text)
            self.counts[label].update(feats)
            self.docs[label] += 1
            self.vocab.update(feats)
        self._totals = {k: sum(c.values()) for k, c in self.counts.items()}
        return self

    def _loglik(self, feat: str, label: int) -> float:
        return math.log((self.counts[label][feat] + self.alpha) / (self._totals[label] + self.alpha * len(self.vocab)))

    def proba(self, text: str) -> float:
        """Probability that `text` is an injection attempt."""
        n = sum(self.docs.values())
        score = {k: math.log(self.docs[k] / n) for k in (0, 1)}
        for f in features(text):
            if f in self.vocab:
                for k in (0, 1):
                    score[k] += self._loglik(f, k)
        diff = max(min(score[0] - score[1], 50.0), -50.0)
        return 1.0 / (1.0 + math.exp(diff))

    def explain(self, text: str, top: int = 5) -> list[tuple[str, float]]:
        """N-grams in `text` ranked by how much they favour 'injection'."""
        weights = {f: self._loglik(f, 1) - self._loglik(f, 0) for f in set(features(text)) if f in self.vocab}
        ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
        return [(f, round(w, 2)) for f, w in ranked[:top] if w > 0]


_default: NaiveBayes | None = None


def default_model() -> NaiveBayes:
    global _default
    if _default is None:
        _default = NaiveBayes().fit(load_jsonl("train.jsonl"))
    return _default
