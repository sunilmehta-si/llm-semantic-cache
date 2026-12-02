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
