import json

import httpx
import pytest

from bench.threshold import embed_all, main, sweep


def test_sweep_counts_hits_and_false_hits():
    sims = [0.99, 0.95, 0.90, 0.97, 0.85]
    labels = [1, 1, 1, 0, 0]
    rows = {r["threshold"]: r for r in sweep(sims, labels, [0.85, 0.95, 0.98])}
    assert rows[0.85] == {"threshold": 0.85, "hit_rate": 1.0, "false_hit_rate": 1.0, "precision": 0.6,
                          "hits": 3, "false_hits": 2}
    assert rows[0.95]["hit_rate"] == pytest.approx(2 / 3) and rows[0.95]["false_hit_rate"] == 0.5
    assert rows[0.98]["false_hit_rate"] == 0.0 and rows[0.98]["precision"] == 1.0


def fake_embeddings(request: httpx.Request):
    body = json.loads(request.content)
    vec = {"refund window?": [1, 0], "how long to return?": [0.96, 0.28], "flights NY to LA": [0, 1],
           "flights LA to NY": [0.05, 1]}
    data = [{"index": i, "embedding": vec[t]} for i, t in enumerate(body["input"])]
    return httpx.Response(200, json={"data": list(reversed(data))})   # order restored by index


def test_embed_all_batches_and_keeps_order():
    with httpx.Client(transport=httpx.MockTransport(fake_embeddings), base_url="http://e") as c:
        v = embed_all(c, "m", ["refund window?", "flights NY to LA", "how long to return?"], batch=2)
    assert v.shape == (3, 2)
    assert v[1] == pytest.approx([0, 1])


def test_main_writes_results(tmp_path, monkeypatch, capsys):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("\n".join(json.dumps(p) for p in [
        {"q1": "refund window?", "q2": "how long to return?", "label": 1},
        {"q1": "flights NY to LA", "q2": "flights LA to NY", "label": 0},   # same words, other meaning
    ]))
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(fake_embeddings), **kw))
    out = tmp_path / "r.json"
    main(["--pairs", str(pairs), "--embed-url", "http://e", "--model", "m", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["pairs"] == 2 and res["same_meaning"] == 1
    row = next(r for r in res["rows"] if r["threshold"] == 0.95)
    assert row["hit_rate"] == 1.0 and row["false_hit_rate"] == 1.0   # word order fooled this "model"
    assert "| 0.95 | 100.0% | 100.0% | 50.0% |" in capsys.readouterr().out


def test_overhead_questions_are_far_apart_and_hits_share_their_words():
    import importlib.util
    from pathlib import Path

    import numpy as np

    from bench.overhead import BASE_Q, new_question
    spec = importlib.util.spec_from_file_location("stub", Path(__file__).resolve().parents[1] / "hack/stub_server.py")
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    vecs = np.array([stub.embedding(new_question(i)) for i in range(1200)])
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, 0)
    assert sims.max() < 0.95                                  # every "miss" question is a miss
    base = np.array(stub.embedding(BASE_Q + "?"))
    assert base @ np.array(stub.embedding(BASE_Q + "!!!")) > 0.9999


@pytest.mark.parametrize("n", ["0", "-5", "1950", "5000"])
def test_overhead_refuses_a_count_it_cannot_measure(n, tmp_path, capsys):
    """The semantic questions grow by a mark each, and past SEMCACHE_MAX_SEMANTIC_CHARS they are misses: -n 5000
    stopped half way with "expected semantic, got miss", and -n 0 after the first path with a traceback."""
    from bench.overhead import main as overhead
    with pytest.raises(SystemExit) as e:
        overhead(["--semcache", "http://127.0.0.1:1", "--model", "http://127.0.0.1:1", "--admin-token", "t",
                  "--store", "memory", "-n", n, "--out", str(tmp_path / "o.json")])
    assert e.value.code == 2 and "-n must be from 1 to" in capsys.readouterr().err


def test_the_guard_benchmark_takes_pairs_that_all_have_one_label():
    # A pairs file of paraphrases only (or of different questions only) went through bench/threshold.py, which
    # reports a rate over no pairs as 0, and then stopped bench/guard.py with a ZeroDivisionError.
    from bench.guard import evaluate
    pairs = [{"q1": "refund window in 2024?", "q2": "refund window for 2024?", "label": 1},
             {"q1": "tax rules for 2024", "q2": "tax rules for 2025", "label": 1}]
    sims, labels = [0.97, 0.96], [1, 1]
    assert sweep(sims, labels, [0.95])[0]["false_hit_rate"] == 0.0
    none, numbers = evaluate(pairs, sims, labels, 0.95, sets=[(), ("numbers",)])
    assert (none["hits"], none["hit_rate"], none["false_hit_rate"]) == (2, 1.0, 0.0)
    assert (numbers["hits"], numbers["hit_rate"], numbers["false_hit_rate"]) == (1, 0.5, 0.0)
    different = evaluate([{**p, "label": 0} for p in pairs], sims, [0, 0], 0.95, sets=[()])[0]
    assert (different["false_hits"], different["hit_rate"], different["false_hit_rate"]) == (2, 0.0, 1.0)
