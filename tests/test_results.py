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


GUARDS = {(m, d): ROOT / f"results/guard-{m}-{d}.json" for m, d in RUNS}
NAMES = {(): "none", ("numbers",): "`numbers`", ("negation",): "`negation`",
         ("numbers", "negation"): "`numbers,negation`", ("order",): "same words, other order *",
         ("numbers", "negation", "order"): "`numbers,negation` + order *"}


def guard(model, data):
    return {tuple(r["checks"]): r for r in json.loads(GUARDS[(model, data)].read_text())["rows"]}


@pytest.mark.parametrize("key", GUARDS)
def test_each_guard_file_starts_from_its_threshold_run(key):
    g, res = json.loads(GUARDS[key].read_text()), load(*key)
    assert g["threshold"] == 0.95 and g["pairs"] == res["pairs"] and g["model"] == res["model"]
    none, t = guard(*key)[()], row(res, 0.95)
    assert none["hits"] == t["hits"] and none["false_hits"] == t["false_hits"]   # no checks: the plain sweep
    for r in guard(*key).values():                                              # a check only ever removes hits
        assert r["hits"] <= none["hits"] and r["false_hits"] <= none["false_hits"]


def test_readme_guard_tables_match_the_results():
    readme = (ROOT / "README.md").read_text().split("## The guard", 1)[1]
    for data, title in (("qqp", "**Quora Question Pairs** at 0.95"), ("paws", "**PAWS** at 0.95")):
        section = readme.split(title, 1)[1]
        a, n = guard("all-minilm", data), guard("nomic-embed-text", data)
        for checks, name in NAMES.items():
            x, y = a[checks], n[checks]
            want = (f"| {name} | {pct(x['hit_rate'])} | {pct(x['false_hit_rate'])} | {pct(x['precision'])} "
                    f"| {pct(y['hit_rate'])} | {pct(y['false_hit_rate'])} | {pct(y['precision'])} |")
            assert want in section, want


def refused_share(rows, checks, field):
    return 1 - rows[checks][field] / rows[()][field]


def test_readme_guard_prose_numbers():
    both, order = ("numbers", "negation"), ("order",)
    a, n = guard("all-minilm", "qqp"), guard("nomic-embed-text", "qqp")
    assert round(1 / refused_share(a, both, "false_hits")) == 7           # "1 in 7 (all-minilm)"
    assert round(1 / refused_share(n, both, "false_hits")) == 9           # "1 in 9 (nomic-embed-text)"
    assert refused_share(a, both, "hits") < 0.02 and refused_share(n, both, "hits") < 0.02   # "under 2%"
    for model in ("all-minilm", "nomic-embed-text"):
        p = guard(model, "paws")
        assert 0.135 <= refused_share(p, order, "false_hits") < 0.165         # "14 to 16% of the wrong hits"
        assert 0.065 <= refused_share(p, order, "hits") < 0.075               # "about 7% of the right ones"
        assert p[order]["precision"] < 0.5                                   # "stays under 50%"


def test_readme_cost_table_and_prose_match_the_overhead_results():
    m = json.loads((ROOT / "results/overhead-memory.json").read_text())
    r = json.loads((ROOT / "results/overhead-redis.json").read_text())
    assert m["requests_per_path"] == r["requests_per_path"] == 1000
    assert m["machine"] == r["machine"] == "Darwin arm64" and m["python"] == "3.14.7"
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## What it costs", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ") and " ms |" in line]
    order = ["direct", "bypass", "exact", "semantic", "semantic-10k", "miss"]
    assert len(rows) == len(order)
    for line, path in zip(rows, order, strict=True):
        cells = [c.strip() for c in line.strip("|").split("|")][1:]
        want = [f"{d['paths'][path][k]:.2f} ms" for d in (m, r) for k in ("p50_ms", "p99_ms")]
        assert cells == want, (path, cells, want)
    mp, rp = m["paths"], r["paths"]
    assert f"A bypass costs {mp['bypass']['p50_ms'] - mp['direct']['p50_ms']:.2f} ms more" in section
    assert mp["bypass"]["p50_ms"] - mp["direct"]["p50_ms"] < 1                     # "under a millisecond"
    assert mp["exact"]["p50_ms"] < mp["bypass"]["p50_ms"] - mp["direct"]["p50_ms"]  # "cheaper than the hop"
    assert f"{mp['exact']['p50_ms']:.2f} ms: one store read" in section
    assert round(mp["semantic"]["p50_ms"]) == 1 and f"{rp['semantic']['p50_ms']:.1f} ms in Redis" in section
    assert f"{mp['semantic-10k']['p50_ms']:.1f} ms\n  and {rp['semantic-10k']['p50_ms']:.1f} ms at 10,000" in section
    assert f"{mp['miss']['p50_ms']:.1f} ms (memory) to {rp['miss']['p50_ms']:.1f} ms (Redis)" in section
