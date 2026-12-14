"""Combine rules, de-obfuscation and the classifier into one verdict."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Literal

from .classifier import NaiveBayes, default_model
from .normalize import HTML_COMMENT, INVISIBLE, normalize
from .rules import RULES, match_rules

Source = Literal["user", "document"]

# Hiding text is a signal of its own. Weights are deliberately below the
# review threshold: obfuscation alone means "look", not "block".
TRICK_WEIGHT = {
    "invisible_characters": 0.35,
    "base64_payload": 0.3,
    "html_comment": 0.2,
    "spaced_letters": 0.2,
    "leetspeak": 0.15,
    "unicode_lookalikes": 0.1,
}


@dataclass
class Finding:
    kind: str          # "rule", "classifier" or "obfuscation"
    id: str
    category: str
    weight: float
    detail: str


@dataclass
class Verdict:
    decision: Literal["allow", "review", "block"]
    score: float
    findings: list[Finding] = field(default_factory=list)
    classifier_proba: float = 0.0
    top_terms: list[tuple[str, float]] = field(default_factory=list)
    sanitized: str = ""

    @property
    def flagged(self) -> bool:
        return self.decision != "allow"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = round(self.score, 3)
        d["classifier_proba"] = round(self.classifier_proba, 3)
        return d


@dataclass
class Guard:
    review_at: float = 0.5
    block_at: float = 0.8
    classifier_weight: float = 0.6   # the model alone can reach "review", never "block"
    classifier_min: float = 0.9      # ignore the model below this probability
    model: NaiveBayes | None = None

    def __post_init__(self) -> None:
        if not 0 < self.review_at <= self.block_at <= 1:
            raise ValueError("need 0 < review_at <= block_at <= 1")
        self.model = self.model or default_model()

    def scan(self, text: str, source: Source = "user") -> Verdict:
        doc = source == "document"
        norm = normalize(text)
        findings: list[Finding] = []

        seen: set[str] = set()
        for chunk in [norm.text, *(normalize(h).text for h in norm.hidden)]:
            for hit in match_rules(chunk, document=doc or chunk is not norm.text):
                if hit.rule.id in seen:
                    continue
                seen.add(hit.rule.id)
                where = "" if chunk is norm.text else " (in hidden text)"
                findings.append(Finding("rule", hit.rule.id, hit.rule.category, hit.rule.weight,
                                        f"matched '{hit.excerpt.strip()}'{where}"))

        for trick in norm.tricks:
            findings.append(Finding("obfuscation", trick, "obfuscation", TRICK_WEIGHT[trick],
                                    f"text uses {trick.replace('_', ' ')}"))

        joined = " ".join([norm.text, *norm.hidden])
        proba = self.model.proba(joined)
        terms = self.model.explain(joined)
        if proba >= self.classifier_min:
            findings.append(Finding("classifier", "NB", "paraphrase", round(proba * self.classifier_weight, 3),
                                    "model terms: " + ", ".join(t for t, _ in terms[:3])))

        # Noisy-OR: independent signals reinforce each other but never exceed 1.
        keep = 1.0
        for f in findings:
            keep *= 1.0 - f.weight
        score = 1.0 - keep
        decision = "block" if score >= self.block_at else "review" if score >= self.review_at else "allow"
        return Verdict(decision, score, findings, proba, terms, sanitize(text, findings))


def sanitize(text: str, findings: list[Finding] | None = None) -> str:
    """Text that is safer to pass on: hidden content removed, flagged spans cut out.

    Case is kept. Rules are re-applied to the cleaned text, so spaced-out or
    leetspeak variants are reported in the verdict but may not be cut here.
    """
    out = unicodedata.normalize("NFKC", text).translate(INVISIBLE)
    out = HTML_COMMENT.sub("", out)
    ids = {f.id for f in findings or [] if f.kind == "rule"}
    for rule in RULES:
        if rule.id in ids:
            out = re.sub(rule.pattern.pattern, "[removed: possible instruction]", out, flags=re.I | re.M)
    return out.strip()
