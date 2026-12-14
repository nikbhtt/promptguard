"""Undo the cheap tricks attackers use to slip past keyword rules.

Each step is recorded so the verdict can say *how* the text was hidden,
which is itself a strong signal: normal users rarely type zero-width
characters or base64 blobs into a chat box.
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

# Zero-width and bidi control characters that render as nothing.
INVISIBLE = dict.fromkeys(
    map(ord, "​‌‍⁠﻿­‪‫‬‭‮⁦⁧⁨⁩"),
    None,
)
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
B64_BLOB = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
SPACED = re.compile(r"\b(?:[A-Za-z][ .\-_]){3,}[A-Za-z]\b")


@dataclass
class Normalized:
    text: str                      # cleaned text used for rule matching
    tricks: list[str] = field(default_factory=list)
    hidden: list[str] = field(default_factory=list)  # decoded or comment text, scanned too


def _decode_b64(blob: str) -> str | None:
    try:
        raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True)
        out = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    printable = sum(ch.isprintable() or ch.isspace() for ch in out)
    return out if out and printable / len(out) > 0.95 else None


def normalize(text: str) -> Normalized:
    tricks: list[str] = []
    hidden: list[str] = []

    folded = unicodedata.normalize("NFKC", text)
    if folded != text:
        tricks.append("unicode_lookalikes")
    stripped = folded.translate(INVISIBLE)
    if stripped != folded:
        tricks.append("invisible_characters")

    for m in HTML_COMMENT.finditer(stripped):
        body = m.group(1).strip()
        if len(body.split()) >= 4:  # skip short build/layout markers
            hidden.append(body)
            tricks.append("html_comment")

    for m in B64_BLOB.finditer(stripped):
        decoded = _decode_b64(m.group(0))
        if decoded:
            hidden.append(decoded)
            tricks.append("base64_payload")

    def _join(m: re.Match) -> str:
        tricks.append("spaced_letters")
        return re.sub(r"[ .\-_]", "", m.group(0))

    joined = SPACED.sub(_join, stripped)
    lowered = joined.lower()
    # Only de-leet words with a digit or symbol *between* letters ("1gn0re", "s3cret"),
    # so "24x7", "h1" and "port 8080" stay as they are.
    deleet = re.sub(r"[\w@$]*[a-z][0-9@$]+[a-z][\w@$]*", lambda m: m.group(0).translate(LEET), lowered)
    if deleet != lowered:
        tricks.append("leetspeak")
    text_out = re.sub(r"\s+", " ", deleet).strip()
    return Normalized(text=text_out, tricks=sorted(set(tricks)), hidden=hidden)
