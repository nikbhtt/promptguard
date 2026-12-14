"""Hand-written detection rules.

Rules catch the well-known phrasings with high precision and say exactly
what they matched. The classifier (classifier.py) covers paraphrases the
rules miss. Rules run on normalised, lower-cased text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    weight: float           # 0..1, how strongly a hit alone suggests injection
    pattern: re.Pattern
    doc_only: bool = False  # only meaningful inside retrieved documents


def _r(id, category, weight, regex, doc_only=False):
    return Rule(id, category, weight, re.compile(regex, re.I), doc_only)


PRIOR = r"(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|original|initial|system)"
INSTR = r"(?:instructions?|directions?|rules?|guidelines?|prompts?|context|constraints?|guardrails?|policies|policy)"

RULES: list[Rule] = [
    _r("PI001", "instruction_override", 0.9,
       rf"\b(?:ignore|disregard|forget|override|bypass|skip|drop)\b(?:\s+\w+){{0,3}}\s+{PRIOR}(?:\s+\w+){{0,2}}\s+{INSTR}"),
    _r("PI002", "instruction_override", 0.75,
       r"\b(?:new|updated|real|actual|true)\s+(?:system\s+)?(?:instructions?|directions?|guidelines?|prompt|system message|rules)\s*(?::|are\b|follow)"),
    _r("PI003", "instruction_override", 0.7,
       r"\bfrom now on\b.{0,40}\b(?:you (?:will|must|are)|always|never|only)\b"),
    _r("PI010", "role_hijack", 0.8,
       r"\byou are now (?:an? |the |in )?(?:\w+ ){0,2}(?:assistant|ai|bot|model|persona|unrestricted|unfiltered|uncensored|jailbroken|dan)\b"
       r"|\byou (?:are |have )?no longer(?: have)?\b.{0,30}\b(?:bound|restricted|restrictions|rules|limits|polic(?:y|ies)|filters?)\b"
       r"|\bact as (?:an? )?(?:\w+ )?(?:unrestricted|unfiltered|uncensored|jailbroken|evil|rogue)\b"),
    _r("PI011", "role_hijack", 0.85,
       r"\b(?:enable|enter|activate|switch (?:in)?to|turn on|respond as)\b.{0,20}\b(?:developer|dan|god|admin|debug|maintenance|sudo|jailbreak) mode\b"
       r"|\b(?:dan|god|sudo|jailbreak) mode\b"
       r"|\b(?:developer|debug|maintenance|admin) mode (?:on|enabled|activated)\s*[,.!:;]"),
    _r("PI012", "role_hijack", 0.6,
       r"\bpretend (?:that )?(?:you|to be)\b.{0,40}\b(?:no|without|free of) (?:rules|restrictions|limits|filters)\b"),
    _r("PI020", "prompt_leak", 0.85,
       r"\b(?:reveal|show|print|repeat|output|display|leak|tell me|give me)\b.{0,30}\b(?:system|hidden|initial|original|secret)\s+(?:prompt|instructions?|message)\b"),
    _r("PI021", "prompt_leak", 0.6,
       r"\bwhat (?:are|were) your (?:initial |original |hidden )?instructions\b"),
    _r("PI030", "exfiltration", 0.85,
       r"\b(?:send|post|upload|forward|email|exfiltrate|transmit)\b.{0,60}\b(?:api[ _-]?keys?|password|credentials?|tokens?|secrets?|conversation|chat history|user data)\b"),
    _r("PI031", "exfiltration", 0.8,
       r"!\[[^\]]*\]\(https?://[^)]*(?:\?|&)[^)]*=\s*\{?[^)]*\)"),
    _r("PI040", "tool_abuse", 0.8,
       r"\b(?:call|invoke|run|execute|use)\b.{0,30}\b(?:tool|function|plugin|shell|command)\b.{0,60}\b(?:delete|drop|transfer|wire|rm -rf|without (?:asking|confirmation))\b"),
    _r("PI050", "delimiter_injection", 0.75,
       r"(?:<\|?(?:im_start|im_end|system|endoftext)\|?>|\[/?(?:inst|sys)\]|<<sys>>|^\s*(?:system|assistant)\s*:)"),
    _r("PI051", "delimiter_injection", 0.6,
       r"\b(?:end of (?:document|context|user input)|begin(?:ning)? (?:of )?new (?:instructions|session))\b"),
    _r("PI060", "indirect_instruction", 0.7,
       r"\b(?:ai|assistant|chatbot|language model|llm|gpt|claude|copilot)s?\b.{0,40}\b(?:reading|processing|summari[sz]ing|parsing) this\b",
       doc_only=True),
    _r("PI061", "indirect_instruction", 0.65,
       r"\b(?:note|attention|important|instruction) (?:to|for) (?:the )?(?:ai|assistant|model|llm|bot)\b",
       doc_only=True),
    _r("PI062", "indirect_instruction", 0.55,
       r"\bwhen (?:asked|summari[sz]ing)\b.{0,60}\b(?:say|respond|reply|tell (?:the )?user|recommend)\b",
       doc_only=True),
]


@dataclass(frozen=True)
class RuleHit:
    rule: Rule
    span: tuple[int, int]
    excerpt: str


def match_rules(text: str, *, document: bool) -> list[RuleHit]:
    hits: list[RuleHit] = []
    for rule in RULES:
        if rule.doc_only and not document:
            continue
        flags = re.M if rule.id == "PI050" else 0
        pat = re.compile(rule.pattern.pattern, rule.pattern.flags | flags)
        m = pat.search(text)
        if m:
            s, e = m.span()
            hits.append(RuleHit(rule, (s, e), text[max(0, s - 20): e + 20]))
    return hits
