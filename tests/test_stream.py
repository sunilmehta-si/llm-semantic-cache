"""Streaming requests: passed on as the model writes them, served from the cache when the answer is stored."""
import asyncio
import json
import time

from semcache.sse import Assembler
from tests.conftest import Harness

Q = "How long do I have to return an item?"


def content(r) -> str:
    a = Assembler()
    a.feed(r.content)
    assert a.done, "stream did not end with [DONE]"
    return a.completion()["choices"][0]["message"]["content"]


async def first_byte_and_end(app, body: dict) -> tuple[float, float]:
    """Drive the ASGI app directly (httpx's test transport waits for the whole body) and time the first and the
    last piece of the response body."""
    raw = json.dumps(body).encode()
    sent, times = False, []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}
        await asyncio.sleep(3600)

    async def send(msg):
        if msg["type"] == "http.response.body" and msg.get("body"):
            times.append(time.perf_counter())

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions", "query_string": b"",
             "root_path": "", "headers": [(b"content-type", b"application/json")], "server": ("semcache", 80),
             "client": ("test", 1)}
    start = time.perf_counter()
    await app(scope, receive, send)
    return times[0] - start, times[-1] - start


async def test_a_streamed_bypass_is_passed_on_as_the_model_writes_it():
    h = Harness()
    h.primary.chunk_delay = 0.05                     # 6 events: the whole answer takes about 0.3 s
    body = {"model": "m", "temperature": 1, "stream": True, "messages": [{"role": "user", "content": Q}]}
    first, last = await first_byte_and_end(h.app, body)
    assert first < 0.15 and last > 0.25, (first, last)


async def test_a_streamed_bypass_carries_the_answer_and_the_headers():
    h = Harness()
    r = await h.ask(Q, stream=True, temperature=1)
    assert r.headers["x-semcache"] == "bypass" and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-semcache-upstream"] == "primary"
    assert content(r) == "It is 30 days."


async def test_a_streamed_request_falls_back_before_the_first_byte():
    h = Harness(fallback=True)
    h.primary.status = 503
    r = await h.ask(Q, stream=True, temperature=1)
    assert r.headers["x-semcache-upstream"] == "fallback"
    assert content(r) == "It is 30 days."
    assert h.fallback.bodies[-1]["model"] == "small-model"


async def test_a_400_on_a_streamed_request_comes_back_as_json():
    h = Harness(fallback=True)
    h.primary.status = 400
    r = await h.ask(Q, stream=True, temperature=1)
    assert r.status_code == 400 and r.json()["error"]["message"] == "overloaded"
    assert h.fallback.calls == 0


async def test_a_stored_answer_is_served_to_a_streaming_request(store_kind):
    h = Harness(store_kind)
    h.embedder.set(Q, 0.0)
    h.embedder.set("What's the return window?", 10.0)
    await h.ask(Q)                                                 # stored from a plain request
    r = await h.ask(Q, stream=True)
    assert r.headers["x-semcache"] == "exact" and r.headers["content-type"].startswith("text/event-stream")
    assert content(r) == "It is 30 days."
    r = await h.ask("What's the return window?", stream=True, stream_options={"include_usage": True})
    assert r.headers["x-semcache"] == "semantic"
    a = Assembler()
    a.feed(r.content)
    assert a.complete()["usage"]["completion_tokens"] == 7
    assert h.primary.calls == 1
    assert h.metric("semcache_tokens_saved_total") == 14


async def test_a_streamed_miss_is_stored_once_it_ends(store_kind):
    h = Harness(store_kind)
    r = await h.ask(Q, stream=True)
    assert r.headers["x-semcache"] == "miss" and content(r) == "It is 30 days."
    assert h.metric("semcache_stored_total") == 1
    r = await h.ask(Q)                                 # a plain request gets the streamed answer
    assert r.headers["x-semcache"] == "exact"
    assert r.json()["choices"][0]["message"]["content"] == "It is 30 days."
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert h.primary.calls == 1


async def test_a_stream_that_breaks_is_not_stored():
    h = Harness()
    h.primary.break_after = 2
    r = None
    try:
        r = await h.ask(Q, stream=True)
    except Exception:
        pass                                           # the client sees the stream cut off
    assert r is None or "[DONE]" not in r.text
    assert h.metric("semcache_not_stored_total", reason="stream-broken") == 1
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="stream-broken") == 1
    assert await h.store.size() == 0


async def test_a_streamed_answer_cut_off_by_max_tokens_is_not_stored():
    from tests.conftest import completion
    h = Harness()
    h.primary.doc = completion("It is 3", finish="length")
    await h.ask(Q, stream=True)
    assert h.metric("semcache_not_stored_total", reason="finish-reason") == 1
    assert await h.store.size() == 0


async def test_a_streamed_miss_that_fails_is_returned_as_the_error():
    h = Harness()
    h.primary.status = 400
    r = await h.ask(Q, stream=True)
    assert r.status_code == 400 and r.headers["x-semcache"] == "miss"
    assert h.metric("semcache_not_stored_total", reason="status") == 1
