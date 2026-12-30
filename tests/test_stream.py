"""Streaming requests: passed on as the model writes them, served from the cache when the answer is stored."""
import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest

from semcache.app import create_app
from semcache.breaker import CircuitBreaker
from semcache.sse import Assembler
from semcache.upstream import Stream, Target, Upstream
from tests.conftest import Clock, FakeModel, Harness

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


async def test_a_stream_that_breaks_before_its_first_piece_is_answered_by_the_fallback():
    """The primary's 200 was passed on at once, so an engine that died behind it cut the client off with the fallback
    standing by: "a failed primary is followed by the fallback" held for every other failure."""
    h = Harness(fallback=True)
    h.primary.break_after = 0
    r = await h.ask(Q, stream=True)
    assert r.headers["x-semcache-upstream"] == "fallback" and content(r) == "It is 30 days."
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="error") == 1
    assert h.metric("semcache_upstream_streams_total", upstream="primary") == 0   # the client was sent none


async def test_a_stream_that_breaks_after_its_first_piece_does_not_fall_back():
    h = Harness(fallback=True)
    h.primary.break_after = 1
    with pytest.raises(httpx.ReadError):
        await h.ask(Q, stream=True)
    assert h.fallback.calls == 0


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


async def test_a_streamed_miss_records_usage_without_showing_it_to_a_client_that_did_not_ask():
    h = Harness()
    r = await h.ask(Q, stream=True)
    assert h.primary.bodies[-1]["stream_options"] == {"include_usage": True}
    assert '"usage"' not in r.text and r.text.endswith("data: [DONE]\n\n")
    assert content(r) == "It is 30 days."
    await h.ask(Q)
    assert h.metric("semcache_tokens_saved_total") == 7


async def test_a_client_that_asked_for_usage_still_gets_it():
    h = Harness()
    r = await h.ask(Q, stream=True, stream_options={"include_usage": True})
    assert '"usage"' in r.text


async def test_stream_usage_can_be_turned_off_for_servers_that_refuse_stream_options():
    h = Harness(stream_usage=False)
    await h.ask(Q, stream=True)
    assert "stream_options" not in h.primary.bodies[-1]


def test_drop_usage_keeps_every_other_event_whole():
    from semcache.sse import DropUsage
    raw = (b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
           b'data: {"choices":[],"usage":{"completion_tokens":1}}\r\n\r\n'
           b": keep-alive\n\ndata: [DONE]\n\n")
    for size in (1, 5, len(raw)):
        d, out = DropUsage(), b""
        for i in range(0, len(raw), size):
            out += d.feed(raw[i:i + size])
        out += d.flush()
        assert out == raw.replace(b'data: {"choices":[],"usage":{"completion_tokens":1}}\r\n\r\n', b"")


def test_stream_usage_setting_parses_as_a_switch():
    from semcache.config import Settings
    assert Settings.from_env({"SEMCACHE_STREAM_USAGE": "false"}).stream_usage is False
    assert Settings.from_env({"SEMCACHE_STREAM_USAGE": "1"}).stream_usage is True


def test_readme_no_longer_lists_streaming_as_a_bypass():
    from pathlib import Path

    from semcache.keys import IGNORED_FIELDS
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    bypass = readme.split("1. **Bypass.**", 1)[1].split("2. **Exact match.**", 1)[0]
    assert "stream" not in bypass.lower()
    assert "## Streaming" in readme and "stream" in IGNORED_FIELDS


async def test_an_error_body_that_breaks_off_is_a_failed_call_and_the_fallback_answers():
    """A 503 whose body is cut off while it is read used to escape as an exception: a 500 for the client, no
    fallback, and the breaker never told."""
    async def broken_body():
        yield b'{"error": '
        raise httpx.ReadError("peer closed connection")

    def primary(request):
        return httpx.Response(503, headers={"content-type": "application/json"}, content=broken_body())

    def fallback(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    seen = []
    b1, b2 = CircuitBreaker(1, 30, Clock()), CircuitBreaker(1, 30, Clock())
    up = Upstream([Target("primary", httpx.AsyncClient(transport=httpx.MockTransport(primary), base_url="http://p"),
                          b1),
                   Target("fallback", httpx.AsyncClient(transport=httpx.MockTransport(fallback),
                                                        base_url="http://f"), b2)],
                  on_result=lambda name, outcome: seen.append((name, outcome)))
    reply = await up.stream({"model": "m", "stream": True, "messages": []})
    assert isinstance(reply, Stream) and reply.upstream == "fallback"
    assert seen == [("primary", "error"), ("fallback", "ok")]
    assert b1.state == "open"
    await reply.response.aclose()


async def test_streams_are_counted_so_the_breaking_streams_alert_divides_by_streams():
    h = Harness()
    await h.ask(Q)                                   # a non-streamed miss: not a stream
    await h.ask("Where is my order?", stream=True)   # a streamed miss
    h.primary.break_after = 2
    try:
        await h.ask("Can I pay later?", stream=True)
    except Exception:
        pass
    assert h.metric("semcache_upstream_streams_total", upstream="primary") == 2
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="stream-broken") == 1
    alerts = (Path(__file__).resolve().parents[1] / "deploy/alerts.yaml").read_text()
    assert "/ sum by (namespace, pod) (rate(semcache_upstream_streams_total[10m]))" in alerts


async def test_a_compressed_stream_reaches_the_client_decoded_and_is_stored():
    """A gateway or proxy in front of the model may gzip a stream (httpx asks for gzip by default). The chunks were
    passed on raw: the client got gzip bytes without a Content-Encoding header, and the answer was never stored."""
    import gzip


    plain = FakeModel()

    async def gzipped(request):
        r = await plain.handler(request)
        packed = gzip.compress(await r.aread())

        async def pieces():
            yield packed[:20]
            yield packed[20:]

        return httpx.Response(200, headers={"content-type": "text/event-stream", "content-encoding": "gzip"},
                              content=pieces())

    h = Harness()
    client = httpx.AsyncClient(transport=httpx.MockTransport(gzipped), base_url="http://model")
    app = create_app(h.settings, embedder=h.embedder, store=h.store, metrics=h.metrics,
                     upstream=Upstream([Target("primary", client, CircuitBreaker(3, 30, h.clock))]))
    h.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://semcache")
    r = await h.ask(Q, stream=True)
    assert "content-encoding" not in r.headers
    assert content(r) == "It is 30 days."
    assert h.metric("semcache_stored_total") == 1
    assert (await h.ask(Q)).headers["x-semcache"] == "exact"


async def test_a_client_that_hangs_up_before_the_stream_starts_does_not_keep_the_models_connection():
    """The response is cancelled while its headers are being sent, before its first piece: the generator that closes
    the model's stream never runs, and the connection never went back to the pool."""
    class Body(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            Body.closed = True

    def model(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body())

    h = Harness()
    h.app = create_app(h.settings, embedder=h.embedder, store=h.store, metrics=h.metrics, upstream=Upstream(
        [Target("primary", httpx.AsyncClient(transport=httpx.MockTransport(model), base_url="http://model"),
                CircuitBreaker(3, 30, h.clock))]))
    raw = json.dumps({"model": "m", "temperature": 0, "stream": True,
                      "messages": [{"role": "user", "content": Q}]}).encode()
    msgs = [{"type": "http.request", "body": raw, "more_body": False}, {"type": "http.disconnect"}]

    async def receive():
        return msgs.pop(0) if len(msgs) > 1 else msgs[0]

    async def send(msg):
        await asyncio.sleep(0)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "root_path": "", "headers": [], "server": ("semcache", 80), "client": ("test", 1)}
    await h.app(scope, receive, send)
    assert Body.closed


def chunk(**choice) -> bytes:
    return b"data: " + json.dumps({"id": "c", "model": "m", "choices": [
        {"index": 0, "delta": {}, "finish_reason": None, **choice}]}).encode() + b"\n\n"


STOP = chunk(finish_reason="stop") + b"data: [DONE]\n\n"


def streams(monkeypatch, raw: bytes) -> Harness:
    """A Harness whose model streams these bytes."""
    async def handler(self, request):
        self.calls += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=raw)

    monkeypatch.setattr(FakeModel, "handler", handler)
    return Harness()


@pytest.mark.parametrize("odd", [
    b'data: {"choices": [null]}\n\n',
    b'data: {"choices": "none"}\n\n',
    chunk(delta="It is"),
    chunk(delta={"content": [{"type": "text", "text": "It is"}]}),      # content in parts, as Mistral streams it
    chunk(index=None, delta={"content": "It is"}) + chunk(delta={"content": " 30"}),
], ids=["null-choice", "choices-is-text", "delta-is-text", "content-parts", "null-index"])
async def test_a_stream_semcache_cannot_read_still_reaches_the_client_whole(odd, monkeypatch):
    raw = odd + chunk(delta={"content": " days."}) + STOP
    h = streams(monkeypatch, raw)
    r = await h.ask(Q, stream=True)
    assert r.content == raw
    assert h.metric("semcache_not_stored_total", reason="incomplete-stream") == 1
    assert await h.store.size() == 0


async def test_a_client_that_leaves_at_done_does_not_cost_the_answer_its_place_in_the_cache():
    """A client may close the connection once it has read [DONE]. The answer was stored after that, so the hang-up
    cancelled the write to the store halfway, and the streamed miss was a miss again the next time."""
    h = Harness()
    put, left = h.store.put, asyncio.Event()

    async def slow_put(*args, **kwargs):
        await asyncio.sleep(0.02)          # a Redis on the network
        await put(*args, **kwargs)

    h.store.put = slow_put
    raw = json.dumps({"model": "m", "temperature": 0, "stream": True,
                      "messages": [{"role": "user", "content": Q}]}).encode()
    first = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive():
        if first:
            return first.pop()
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        if b"[DONE]" in msg.get("body", b""):
            left.set()

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "root_path": "", "headers": [], "server": ("semcache", 80), "client": ("test", 1)}
    await h.app(scope, receive, send)
    await asyncio.sleep(0.05)
    assert await h.store.size() == 1
    assert h.metric("semcache_stored_total") == 1


async def test_a_model_that_answers_200_and_then_hangs_opens_the_breaker():
    """vLLM sends a stream's 200 before its engine has written a token. Counted as a success there and then, an engine
    that hung never opened the breaker: every streamed request waited out SEMCACHE_UPSTREAM_TIMEOUT."""
    async def hangs():
        raise httpx.ReadTimeout("no data")
        yield b""

    def primary(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=hangs())

    h = Harness(fallback=True)
    breaker = CircuitBreaker(3, 30, h.clock)
    app = create_app(h.settings, embedder=h.embedder, store=h.store, metrics=h.metrics, upstream=Upstream([
        Target("primary", httpx.AsyncClient(transport=httpx.MockTransport(primary), base_url="http://p"), breaker),
        Target("fallback", h.fallback.client(), CircuitBreaker(3, 30, h.clock))]))
    h.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://semcache")
    for _ in range(3):
        assert breaker.state == "closed"
        r = await h.ask("When does it arrive?", stream=True, temperature=1)
        assert r.headers["x-semcache-upstream"] == "fallback" and content(r) == "It is 30 days."
    assert breaker.state == "open"
    r = await h.ask(Q, stream=True)
    assert r.headers["x-semcache-upstream"] == "fallback" and content(r) == "It is 30 days."
    h.clock.t += 30                       # the trial hangs too: open for another reset period, not closed by the 200
    r = await h.ask("Where is my order?", stream=True)
    assert breaker.state == "open" and r.headers["x-semcache-upstream"] == "fallback"


async def test_a_stream_that_breaks_after_it_began_does_not_open_the_breaker():
    h = Harness()
    h.primary.break_after = 2
    for i in range(4):
        with pytest.raises(httpx.ReadError):
            await h.ask(f"question {i}", stream=True)
    h.primary.break_after = None
    assert (await h.ask(Q, stream=True)).status_code == 200


async def test_a_hundred_slow_readers_do_not_make_a_healthy_model_look_down():
    """httpx opens at most 100 connections unless it is told otherwise. With 100 streams going out to slow readers the
    next request waited for a free one until the timeout, got a 502, and the wait counted against the model."""
    from semcache.app import build_upstream
    from semcache.config import Settings
    from semcache.metrics import Metrics

    async def model(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
        await writer.drain()

    server = await asyncio.start_server(model, "127.0.0.1", 0, backlog=200)
    port = server.sockets[0].getsockname()[1]
    up = build_upstream(Settings(upstream_url=f"http://127.0.0.1:{port}", upstream_timeout=0.5, breaker_failures=1),
                        Metrics())
    body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": Q}]}
    held = [await up.stream(body) for _ in range(100)]
    try:
        reply = await up.stream(body)
        assert isinstance(reply, Stream), reply.body
        assert up.targets[0].breaker.state == "closed"
        held.append(reply)
    finally:
        for st in held:
            await st.response.aclose()
        await up.aclose()
        server.close()
