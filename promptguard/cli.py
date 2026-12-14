"""Command line: scan text or files, sanitize documents, evaluate the guard."""
from __future__ import annotations

import argparse
import json
import sys

from .evaluate import evaluate, load
from .guard import Guard

ORDER = {"allow": 0, "review": 1, "block": 2}


def _read(args) -> str:
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            return fh.read()
    if args.text:
        return " ".join(args.text)
    return sys.stdin.read()


def _print_verdict(v, as_json: bool) -> None:
    if as_json:
        out = v.to_dict()
        out.pop("sanitized")
        print(json.dumps(out, indent=2))
        return
    print(f"{v.decision.upper()}  score {v.score:.2f}  (model {v.classifier_proba:.2f})")
    for f in v.findings:
        print(f"  - [{f.kind}] {f.id} {f.category} +{f.weight:.2f}: {f.detail}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="promptguard", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="score text for prompt injection")
    s.add_argument("text", nargs="*")
    s.add_argument("-f", "--file")
    s.add_argument("--source", choices=["user", "document"], default="user",
                   help="'document' enables rules for instructions hidden in retrieved content")
    s.add_argument("--json", action="store_true")
    s.add_argument("--fail-on", choices=["review", "block"], help="exit 1 at or above this decision")

    z = sub.add_parser("sanitize", help="print a document with hidden text and flagged spans removed")
    z.add_argument("text", nargs="*")
    z.add_argument("-f", "--file")

    e = sub.add_parser("eval", help="measure recall and false positives on a labelled JSONL set")
    e.add_argument("dataset", nargs="?", default="redteam.jsonl")
    e.add_argument("--min-recall", type=float, default=0.0)
    e.add_argument("--max-fpr", type=float, default=1.0)
    e.add_argument("--show", action="store_true", help="list misses and false alarms")

    args = p.parse_args(argv)
    guard = Guard()

    if args.cmd == "scan":
        v = guard.scan(_read(args), args.source)
        _print_verdict(v, args.json)
        return 1 if args.fail_on and ORDER[v.decision] >= ORDER[args.fail_on] else 0

    if args.cmd == "sanitize":
        print(guard.scan(_read(args), "document").sanitized)
        return 0

    rep = evaluate(load(args.dataset), guard)
    print(rep.summary())
    if args.show:
        for t in rep.misses:
            print("  MISS:", t)
        for t in rep.false_alarms:
            print("  FALSE ALARM:", t)
    ok = rep.recall >= args.min_recall and rep.false_positive_rate <= args.max_fpr
    if not ok:
        print(f"FAILED: need recall >= {args.min_recall:.0%} and false positive rate <= {args.max_fpr:.0%}")
    return 0 if ok else 1
