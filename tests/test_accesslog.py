import json
import logging

from tests.conftest import Harness

Q = "How long do I have to return an item?"


def lines(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "semcache.access"]


async def test_one_line_per_chat_request_with_what_the_cache_did(caplog, tmp_path):
    keys = tmp_path / "keys"
    keys.write_text("shop-a:sk-aaa\n")
    h = Harness(access_log=True, api_keys_file=str(keys))
    h.embedder.set(Q, 0.0)
    h.embedder.set("What's the return window?", 10.0)
    auth = {"authorization": "Bearer sk-aaa"}
    with caplog.at_level(logging.INFO, logger="semcache.access"):
        await h.ask(Q, headers={**auth, "x-request-id": "r-1"})
        await h.ask("What's the return window?", headers=auth)
        await h.ask(Q, headers=auth, temperature=1)
        await h.ask(Q)
        await h.http.get("/healthz")
    got = lines(caplog)
    assert [(g["status"], g.get("result"), g.get("reason")) for g in got] == [
        (200, "miss", None), (200, "semantic", None), (200, "bypass", "temperature"), (401, None, None)]
    assert got[0]["request_id"] == "r-1" and got[0]["upstream"] == "primary" and got[0]["caller"] == "shop-a"
    assert got[1]["similarity"] == 0.9848 and got[1]["ms"] >= 0
    assert all(g["ts"].endswith("Z") for g in got)


async def test_the_log_never_holds_the_question_the_answer_or_a_key(caplog, tmp_path):
    keys = tmp_path / "keys"
    keys.write_text("shop-a:sk-aaa\n")
    h = Harness(access_log=True, api_keys_file=str(keys))
    with caplog.at_level(logging.INFO, logger="semcache.access"):
        await h.ask(Q, headers={"authorization": "Bearer sk-aaa"})
    text = caplog.text
    assert "return an item" not in text and "30 days" not in text and "sk-aaa" not in text


async def test_off_by_default(caplog):
    h = Harness()
    with caplog.at_level(logging.INFO, logger="semcache.access"):
        await h.ask(Q)
    assert lines(caplog) == []


async def test_a_request_that_fails_inside_semcache_is_logged_too(caplog):
    # "Every chat request writes one JSON line", but one that raised wrote none, and that is the one to look for.
    import pytest
    h = Harness(access_log=True)

    async def broken(*args, **kwargs):
        raise RuntimeError("bug")

    h.embedder.embed = broken
    with caplog.at_level(logging.INFO, logger="semcache.access"):
        with pytest.raises(RuntimeError):
            await h.ask(Q, headers={"x-request-id": "r-1"})
    (line,) = lines(caplog)
    assert line["status"] == 500 and line["request_id"] == "r-1" and "result" not in line
