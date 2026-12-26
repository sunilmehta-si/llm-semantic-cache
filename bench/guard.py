"""What does the guard (semcache/guard.py) refuse, on the threshold benchmark's labelled pairs?

Reads the pairs file and the results file bench/threshold.py wrote for it (its similarities are in the pairs'
order), keeps the pairs at or above the threshold, and reports for each set of checks the paraphrases and the
different questions still served. "order" is not one of the guard's checks: it refuses a pair made of the same words
in another order, and is here to measure whether a word check can catch what PAWS tests.

usage: python -m bench.guard --pairs data/qqp.jsonl --results results/all-minilm-qqp.json \
           --out results/guard-all-minilm-qqp.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from semcache.guard import conflict, tokens

from .threshold import load_pairs

SETS = [(), ("numbers",), ("negation",), ("numbers", "negation"), ("order",), ("numbers", "negation", "order")]


def reordered(q1: str, q2: str) -> bool:
    a, b = tokens(q1), tokens(q2)
    return a != b and Counter(a) == Counter(b)


def refused(q1: str, q2: str, checks: tuple[str, ...]) -> bool:
    guard = tuple(c for c in checks if c != "order")
    return conflict(q1, q2, guard) is not None or ("order" in checks and reordered(q1, q2))


def evaluate(pairs: list[dict], sims: list[float], labels: list[int], threshold: float, sets=SETS) -> list[dict]:
    if len(pairs) != len(sims) or any(int(p["label"]) != lab for p, lab in zip(pairs, labels, strict=False)):
        raise ValueError("the results file was not made from this pairs file")
    pos, neg = sum(labels), len(labels) - sum(labels)
    above = [(p, lab) for p, s, lab in zip(pairs, sims, labels, strict=True) if s >= threshold]
    rows = []
    for checks in sets:
        hits = false = 0
        for p, lab in above:
            if not refused(p["q1"], p["q2"], checks):
                hits += lab
                false += 1 - lab
        # A rate over no pairs is 0, as bench/threshold.py's sweep has it: a file of paraphrases only is a fair input.
        rows.append({"checks": list(checks), "hits": hits, "false_hits": false, "hit_rate": hits / pos if pos else 0.0,
                     "false_hit_rate": false / neg if neg else 0.0,
                     "precision": hits / (hits + false) if hits + false else 1.0})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    res = json.loads(a.results.read_text())
    rows = evaluate(load_pairs(a.pairs, res["pairs"]), res["similarities"], res["labels"], a.threshold)
    out = {"pairs_file": a.pairs.name, "model": res["model"], "threshold": a.threshold, "pairs": res["pairs"],
           "same_meaning": res["same_meaning"], "rows": rows}
    print(f"{res['model']} on {a.pairs.name} at {a.threshold}", file=sys.stderr)
    for r in rows:
        print(f"| {' + '.join(r['checks']) or 'none'} | {r['hit_rate']:.1%} | {r['false_hit_rate']:.1%} "
              f"| {r['precision']:.1%} |")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
