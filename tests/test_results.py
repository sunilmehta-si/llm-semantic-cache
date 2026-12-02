"""The README's benchmark numbers are the ones in results/, and each results file agrees with its own sweep."""
import json
import re
from pathlib import Path

import pytest

from bench.threshold import sweep

ROOT = Path(__file__).resolve().parents[1]
RUNS = {(m, d): ROOT / f"results/{m}-{d}.json" for m in ("all-minilm", "nomic-embed-text") for d in ("qqp", "paws")}


def load(model, data):
    return json.loads(RUNS[(model, data)].read_text())


def row(res, t):
    return next(r for r in res["rows"] if r["threshold"] == t)


@pytest.mark.parametrize("key", RUNS)
def test_each_results_file_matches_a_fresh_sweep_of_its_similarities(key):
    res = load(*key)
    assert len(res["similarities"]) == len(res["labels"]) == res["pairs"]
    assert sum(res["labels"]) == res["same_meaning"]
    for got, want in zip(res["rows"], sweep(res["similarities"], res["labels"]), strict=True):
        assert got["hits"] == want["hits"] and got["false_hits"] == want["false_hits"]


def pct(x):
    return f"{x:.1%}"


def test_readme_tables_match_the_results():
    readme = (ROOT / "README.md").read_text()
    for data, title in (("qqp", "**Quora Question Pairs**"), ("paws", "**PAWS**")):
        section = readme.split(title, 1)[1]
        for t in (0.90, 0.95, 0.98):
            a, n = row(load("all-minilm", data), t), row(load("nomic-embed-text", data), t)
            want = (f"| {t:.2f} | {pct(a['hit_rate'])} | {pct(a['false_hit_rate'])} | {pct(n['hit_rate'])} "
                    f"| {pct(n['false_hit_rate'])} |")
            assert want in section, want


def test_readme_prose_numbers():
    readme = (ROOT / "README.md").read_text()
    q, p = load("all-minilm", "qqp"), load("all-minilm", "paws")
    assert q["pairs"] == 40430 and pct(q["same_meaning"] / q["pairs"]) == "36.8%"
    assert p["pairs"] == 8000 and pct(p["same_meaning"] / p["pairs"]) == "44.2%"
    r = row(q, 0.95)
    assert pct(r["precision"]) == "86.4%" and "86.4%" in readme
    assert round(1 / (1 - r["precision"])) == 7                   # "about 1 cached answer in 7"
    assert round(1 / r["hit_rate"]) == 5                           # "1 paraphrase in 5"
    for model in ("all-minilm", "nomic-embed-text"):               # "within a few points of the 44% base rate"
        for t in (0.85, 0.90, 0.95):
            assert abs(row(load(model, "paws"), t)["precision"] - 0.442) < 0.05
        for data in ("qqp", "paws"):                               # nomic scores higher: more hits and false hits
            for t in (0.90, 0.95, 0.98):
                a, n = row(load("all-minilm", data), t), row(load(model, data), t)
                assert n["hit_rate"] >= a["hit_rate"] and n["false_hit_rate"] >= a["false_hit_rate"]
    assert re.search(r"default threshold is 0\.95", readme)
