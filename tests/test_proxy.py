import asyncio
import json

import httpx
import pytest

from tests.conftest import FakeModel, Harness, completion

Q = "How long do I have to return an item?"
PARAPHRASE = "What's the return window for an item?"
OTHER = "How long does shipping take?"


def angles(h: Harness):
    h.embedder.set(Q, 0.0)
    h.embedder.set(PARAPHRASE, 10.0)   # cosine 0.985: same meaning
    h.embedder.set(OTHER, 30.0)        # cosine 0.866: related, different question


async def test_first_request_goes_to_the_model_and_the_repeat_is_an_exact_hit(store_kind):
    h = Harness(store_kind)
    r1 = await h.ask(Q)
    assert r1.status_code == 200 and r1.headers["x-semcache"] == "miss"
    r2 = await h.ask("  how long do I have to RETURN an item?  ")   # case and spacing are normalised
    assert r2.headers["x-semcache"] == "exact"
    assert r2.json()["choices"][0]["message"]["content"] == "It is 30 days."
    assert h.primary.calls == 1
    assert h.embedder.calls == 1          # an exact hit needs no embedding


async def test_a_paraphrase_above_the_threshold_is_a_semantic_hit(store_kind):
    h = Harness(store_kind)
    angles(h)
    await h.ask(Q)
    r = await h.ask(PARAPHRASE)
    assert r.headers["x-semcache"] == "semantic"
    assert float(r.headers["x-semcache-similarity"]) == pytest.approx(0.9848, abs=1e-3)
    assert h.primary.calls == 1
    assert h.metric("semcache_tokens_saved_total") == 7


async def test_a_related_question_below_the_threshold_goes_to_the_model(store_kind):
    h = Harness(store_kind)
    angles(h)
    await h.ask(Q)
    r = await h.ask(OTHER)
    assert r.headers["x-semcache"] == "miss"
    assert h.primary.calls == 2
    assert h.metric("semcache_best_similarity_count") == 1   # the near-miss is recorded for threshold tuning


async def test_the_threshold_is_the_boundary(store_kind):
    h = Harness(store_kind, threshold=0.86)
    angles(h)
    await h.ask(Q)
    assert (await h.ask(OTHER)).headers["x-semcache"] == "semantic"   # 0.866 >= 0.86


async def test_the_same_vector_is_a_hit_at_a_threshold_of_1():
    """Unit vectors are rounded to 32 bits, so a vector times itself came out a little under 1 for one in three:
    a hit or a miss by the rounding. Those a little over 1 fell outside the similarity histogram's last bucket."""
    h = Harness(threshold=1.0)
    for n in range(40):
        asked, again = f"Where is parcel {n}", f"Where is parcel {n}?"
        h.embedder.angles.update({asked: n * 2.2, again: n * 2.2})
        await h.ask(asked, system=f"Shop {n}")
        r = await h.ask(again, system=f"Shop {n}")
        assert (r.headers["x-semcache"], r.headers.get("x-semcache-similarity")) == ("semantic", "1.0000"), n
    assert h.metric("semcache_best_similarity_bucket", le="1.0") == h.metric("semcache_best_similarity_count") == 40
    h.embedder.angles.update({"near": 0.5, "nearer": 0.0})                       # cos(0.5 degrees) is 0.99996
    await h.ask("near")
    assert (await h.ask("nearer")).headers["x-semcache"] == "miss"


async def test_the_same_question_under_another_system_prompt_never_matches(store_kind):
    h = Harness(store_kind)
    await h.ask(Q, system="You are a support bot for Shop A.")
    r = await h.ask(Q, system="You are a support bot for Shop B.")
    assert r.headers["x-semcache"] == "miss"
    assert h.primary.calls == 2


async def test_the_same_question_after_a_different_conversation_never_matches(store_kind):
    h = Harness(store_kind)
    shoes = [{"role": "user", "content": "I bought shoes."}, {"role": "assistant", "content": "Great."}]
    sofa = [{"role": "user", "content": "I bought a sofa."}, {"role": "assistant", "content": "Great."}]
    await h.ask(Q, history=shoes)
    assert (await h.ask(Q, history=sofa)).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, history=shoes)).headers["x-semcache"] == "exact"


async def test_model_and_max_tokens_are_part_of_the_scope(store_kind):
    h = Harness(store_kind)
    await h.ask(Q)
    assert (await h.ask(Q, model="other")).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, max_tokens=5)).headers["x-semcache"] == "miss"


@pytest.mark.parametrize("fields,headers,reason", [
    ({"temperature": 0.7}, None, "temperature"),
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, None, "tools"),
    ({"n": 2}, None, "n"),
    ({}, {"cache-control": "no-cache"}, "no-cache-header"),
])
async def test_requests_that_must_not_be_cached_go_straight_to_the_model(fields, headers, reason):
    h = Harness()
    for _ in range(2):
        r = await h.ask(Q, headers=headers, **fields)
        assert r.headers["x-semcache"] == "bypass"
        assert r.headers["x-semcache-bypass"] == reason
    assert h.primary.calls == 2
    assert h.embedder.calls == 0
    assert await h.store.size() == 0
    assert h.metric("semcache_bypass_total", reason=reason) == 2


async def test_a_request_without_temperature_is_sampled_so_it_is_not_cached():
    h = Harness()
    body = {"model": "m", "messages": [{"role": "user", "content": Q}]}   # OpenAI's default temperature is 1
    r = await h.http.post("/v1/chat/completions", json=body)
    assert r.headers["x-semcache-bypass"] == "temperature"


async def test_a_cut_off_answer_is_not_stored(store_kind):
    h = Harness(store_kind)
    h.primary.doc = completion("It is 3", finish="length")
    await h.ask(Q)
    assert (await h.ask(Q)).headers["x-semcache"] == "miss"
    assert h.metric("semcache_not_stored_total", reason="finish-reason") == 2


async def test_an_error_is_passed_through_and_not_stored(store_kind):
    h = Harness(store_kind)
    h.primary.status = 400
    r = await h.ask(Q)
    assert r.status_code == 400
    assert h.metric("semcache_not_stored_total", reason="status") == 1
    assert await h.store.size() == 0


async def test_answers_expire_after_the_ttl():
    h = Harness(ttl_seconds=60)
    h.store.clock = h.clock
    await h.ask(Q)
    h.clock.t += 59
    assert (await h.ask(Q)).headers["x-semcache"] == "exact"
    h.clock.t += 2
    assert (await h.ask(Q)).headers["x-semcache"] == "miss"


async def test_the_memory_store_drops_the_oldest_answer_when_full():
    h = Harness(max_entries=2)
    for q in ("q1", "q2", "q3"):
        await h.ask(q)
    assert await h.store.size() == 2
    assert (await h.ask("q1")).headers["x-semcache"] == "miss"
    assert (await h.ask("q3")).headers["x-semcache"] == "exact"


async def test_fifty_identical_misses_at_once_make_one_model_call(store_kind):
    h = Harness(store_kind)
    h.primary.delay = 0.05
    rs = await asyncio.gather(*(h.ask(Q) for _ in range(50)))
    assert {r.status_code for r in rs} == {200}
    assert h.primary.calls == 1
    assert sum(r.headers.get("x-semcache-shared") == "1" for r in rs) == 49
    assert h.metric("semcache_singleflight_shared_total") == 49
    assert h.app.state.flight.in_flight() == 0


async def test_fifty_identical_misses_at_once_embed_the_question_once():
    """Single-flight shares the model call, but each of the 50 had already sent the question to the embedding
    server: the vectors cache only helps once a vector is in it."""
    h = Harness()
    h.embedder.delay = 0.05
    rs = await asyncio.gather(*(h.ask(Q) for _ in range(50)))
    assert {r.status_code for r in rs} == {200}
    assert h.embedder.calls == 1 and h.primary.calls == 1
    assert h.metric("semcache_embed_cache_total", result="miss") == 1
    assert h.metric("semcache_embed_cache_total", result="hit") == 49


async def test_an_embedding_failure_is_shared_by_those_waiting_and_not_remembered():
    h = Harness()
    h.embedder.delay, h.embedder.fail = 0.05, True
    rs = await asyncio.gather(*(h.ask(Q) for _ in range(5)))
    assert {r.headers["x-semcache-bypass"] for r in rs} == {"embed-error"}
    assert h.embedder.calls == 1
    h.embedder.fail = False
    assert (await h.ask(Q)).headers["x-semcache"] == "miss"    # the failure was not kept: embedded again
    assert h.embedder.calls == 2


async def test_a_failed_call_is_shared_too_and_the_next_request_tries_again():
    h = Harness()
    h.primary.delay, h.primary.status = 0.05, 500
    rs = await asyncio.gather(*(h.ask(Q) for _ in range(10)))
    assert {r.status_code for r in rs} == {500}
    assert h.primary.calls == 1
    h.primary.status = 200
    assert (await h.ask(Q)).status_code == 200
    assert h.primary.calls == 2


async def test_when_the_embedding_server_fails_the_cache_steps_aside():
    h = Harness()
    h.embedder.fail = True
    r = await h.ask(Q)
    assert r.status_code == 200
    assert r.headers["x-semcache-bypass"] == "embed-error"
    assert h.primary.calls == 1


async def test_the_breaker_opens_after_repeated_failures_and_the_fallback_answers():
    h = Harness(fallback=True)
    h.primary.raise_error = True
    for i in range(3):
        r = await h.ask(f"q{i}")
        assert r.status_code == 200 and r.headers["x-semcache-upstream"] == "fallback"
    assert h.primary.calls == 3
    r = await h.ask("q4")                       # breaker open: the primary is not even tried
    assert r.headers["x-semcache-upstream"] == "fallback"
    assert h.primary.calls == 3
    assert h.fallback.bodies[-1]["model"] == "small-model"
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="breaker-open") == 1
    metrics = (await h.http.get("/metrics")).text
    assert 'semcache_breaker_open{upstream="primary"} 1.0' in metrics


async def test_the_breaker_lets_one_trial_through_after_the_reset_time_and_closes_on_success():
    h = Harness(fallback=True)
    h.primary.raise_error = True
    for i in range(3):
        await h.ask(f"q{i}")
    h.primary.raise_error = False
    h.clock.t += 30
    r = await h.ask("q-trial")
    assert r.headers["x-semcache-upstream"] == "primary"
    assert (await h.ask("q-next")).headers["x-semcache-upstream"] == "primary"


async def test_with_every_breaker_open_the_answer_is_503_with_retry_after():
    h = Harness()
    h.primary.status = 503
    for i in range(3):
        assert (await h.ask(f"q{i}")).status_code == 503
    r = await h.ask("q-after")
    assert r.status_code == 503
    assert r.headers["retry-after"] == "30"
    assert h.primary.calls == 3


async def test_a_429_is_retried_on_the_fallback_but_a_400_is_not():
    h = Harness(fallback=True)
    h.primary.status = 429
    assert (await h.ask("a")).headers["x-semcache-upstream"] == "fallback"
    h.primary.status = 400
    r = await h.ask("b")
    assert r.status_code == 400 and r.headers["x-semcache-upstream"] == "primary"
    assert h.fallback.calls == 1


async def test_a_body_that_is_not_json_is_a_400():
    h = Harness()
    r = await h.http.post("/v1/chat/completions", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 400


async def test_health_readiness_and_metrics():
    h = Harness()
    assert (await h.http.get("/healthz")).json() == {"status": "ok"}
    assert (await h.http.get("/readyz")).json() == {"status": "ready"}
    await h.ask(Q)
    await h.ask(Q)
    text = (await h.http.get("/metrics")).text
    assert 'semcache_requests_total{result="miss"} 1.0' in text
    assert 'semcache_requests_total{result="exact"} 1.0' in text
    assert "semcache_entries 1.0" in text


async def test_answers_held_is_not_exported_as_zero_for_a_shared_store():
    """semcache_entries is set from the memory store only. With Redis (deploy/semcache.yaml's store) it was exported
    as 0 on every pod, and the dashboard's Answers held panel showed 0 answers held for a full cache."""
    h = with_store(BrokenStore())
    text = (await h.http.get("/metrics")).text
    assert "semcache_entries" not in text
    assert "semcache_requests_total" in text or "semcache_build_info" in text


async def test_an_answer_that_calls_a_tool_is_not_stored():
    h = Harness()
    doc = completion()
    doc["choices"][0]["message"]["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "f"}}]
    h.primary.doc = doc
    await h.ask(Q)
    assert h.metric("semcache_not_stored_total", reason="tool-calls") == 1
    assert await h.store.size() == 0


async def test_response_format_and_stop_are_part_of_the_scope():
    h = Harness()
    await h.ask(Q)
    assert (await h.ask(Q, response_format={"type": "json_object"})).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, stop=["\n"])).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, user="someone-else")).headers["x-semcache"] == "exact"


async def test_a_big_scope_is_searched_on_a_worker_thread(monkeypatch):
    import semcache.store as store_mod
    h = Harness(max_entries=5000)
    calls = []
    real = store_mod.asyncio.to_thread

    async def spy(fn, *args):
        calls.append(fn)
        return await real(fn, *args)

    monkeypatch.setattr(store_mod.asyncio, "to_thread", spy)
    from semcache.keys import cache_key
    from tests.test_parts import body
    vec = await h.embedder.embed("x")

    def key(q):
        return cache_key(body(q, system="You are a support bot."), h.settings.embed_model)

    for i in range(2000):
        await h.store.put(key(f"q{i}"), vec, completion())
    await h.ask("first search: 2,000 entries, on the event loop")
    assert calls == []
    await h.store.put(key("q2000"), vec, completion())
    await h.ask("second search: 2,002 entries, on a thread")
    assert len(calls) == 1


class BrokenStore:
    """A store whose backend is down: every call raises, as redis-py does when the server is gone."""

    def __init__(self, fail=("get", "search", "put")):
        self.fail = set(fail)
        self.puts = 0

    async def get(self, exact):
        if "get" in self.fail:
            raise ConnectionError("Error 111 connecting to redis:6379. Connection refused.")

    async def search(self, scope, vec):
        if "search" in self.fail:
            raise TimeoutError("Timeout reading from redis:6379")

    async def put(self, key, vec, response):
        self.puts += 1
        if "put" in self.fail:
            raise ConnectionError("Connection reset by peer")

    async def size(self):
        return 0

    async def ping(self):
        raise ConnectionError("Connection refused")

    async def aclose(self):
        pass


def with_store(store, **overrides) -> Harness:
    h = Harness(**overrides)
    from semcache.app import create_app
    from semcache.breaker import CircuitBreaker
    from semcache.upstream import Target, Upstream
    targets = [Target("primary", h.primary.client(), CircuitBreaker(3, 30.0, h.clock))]
    h.store = store
    h.app = create_app(h.settings, embedder=h.embedder, store=store, upstream=Upstream(targets), metrics=h.metrics)
    h.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app), base_url="http://semcache")
    return h


@pytest.mark.parametrize("op", ["get", "search"])
async def test_when_the_store_is_down_requests_still_reach_the_model(op):
    h = with_store(BrokenStore(fail=(op,)))
    r = await h.ask(Q)
    assert r.status_code == 200
    assert r.headers["x-semcache"] == "bypass" and r.headers["x-semcache-bypass"] == "store-error"
    assert h.primary.calls == 1
    assert h.metric("semcache_store_errors_total", op=op) == 1
    assert (await h.http.get("/readyz")).status_code == 503


async def test_an_answer_the_store_cannot_write_is_still_returned():
    h = with_store(BrokenStore(fail=("put",)))
    r = await h.ask(Q)
    assert r.status_code == 200 and r.headers["x-semcache"] == "miss"
    assert r.json()["choices"][0]["message"]["content"] == "It is 30 days."
    assert h.metric("semcache_not_stored_total", reason="store-error") == 1
    assert h.metric("semcache_store_errors_total", op="put") == 1


async def test_a_redis_that_cannot_be_reached_is_a_bypass_not_a_500():
    import redis.asyncio as aioredis

    from semcache.store import RedisStore
    dead = RedisStore(aioredis.from_url("redis://127.0.0.1:1/0", socket_connect_timeout=0.2), 60)
    h = with_store(dead)
    r = await h.ask(Q)
    assert r.status_code == 200 and r.headers["x-semcache-bypass"] == "store-error"


async def test_a_question_sent_as_text_parts_is_the_same_question_as_a_string():
    h = Harness()
    await h.ask(Q)
    msgs = [{"role": "system", "content": "You are a support bot."},
            {"role": "user", "content": [{"type": "text", "text": Q}]}]
    r = await h.http.post("/v1/chat/completions", json={"model": "m", "temperature": 0, "messages": msgs})
    assert r.headers["x-semcache"] == "exact"
    assert h.primary.calls == 1


async def test_a_question_with_an_image_is_not_cached():
    h = Harness()
    parts = [{"type": "text", "text": "What is in this picture?"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    msgs = [{"role": "user", "content": parts}]
    for _ in range(2):
        r = await h.http.post("/v1/chat/completions", json={"model": "m", "temperature": 0, "messages": msgs})
        assert r.headers["x-semcache-bypass"] == "non-text-content"
    assert h.primary.calls == 2


async def test_a_temperature_that_is_not_a_number_goes_to_the_model_not_a_500():
    h = Harness()
    msgs = [{"role": "user", "content": Q}]
    for value, reason in ((None, "temperature"), ("hot", "invalid-temperature"), (True, "invalid-temperature")):
        r = await h.http.post("/v1/chat/completions", json={"model": "m", "temperature": value, "messages": msgs})
        assert r.status_code == 200 and r.headers["x-semcache-bypass"] == reason, value
    assert h.metric("semcache_stored_total") == 0


async def test_nan_and_infinity_are_not_json_and_are_refused_with_a_400():
    """Python's JSON reader accepts them; httpx will not send them on, so the request was a 500 at the model call."""
    h = Harness()
    for constant in ("NaN", "Infinity", "-Infinity"):
        raw = json.dumps({"model": "m", "temperature": "X", "messages": [{"role": "user", "content": Q}]})
        r = await h.http.post("/v1/chat/completions", content=raw.replace('"X"', constant),
                              headers={"content-type": "application/json"})
        assert r.status_code == 400, constant
    assert h.primary.calls == 0


async def test_a_body_over_the_limit_is_refused_before_it_is_read():
    h = Harness(max_body_bytes=1000)
    r = await h.ask("x" * 2000)
    assert r.status_code == 413
    assert h.primary.calls == 0 and h.embedder.calls == 0
    assert h.metric("semcache_rejected_total", reason="too-large") == 1
    assert (await h.ask("short")).status_code == 200


async def test_a_chunked_body_over_the_limit_is_refused_too():
    h = Harness(max_body_bytes=1000)

    async def chunks():
        for _ in range(20):
            yield b"x" * 100

    r = await h.http.post("/v1/chat/completions", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413


async def test_request_ids_and_trace_context_reach_the_model_but_client_credentials_do_not():
    h = Harness()
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    await h.ask(Q, headers={"traceparent": tp, "x-request-id": "r-1", "authorization": "Bearer client-key",
                            "cookie": "session=1"})
    await h.ask(Q, headers={"traceparent": tp}, temperature=1)      # bypass path too
    for sent in h.primary.headers:
        assert sent["traceparent"] == tp
        assert "authorization" not in sent and "cookie" not in sent
    assert h.primary.headers[0]["x-request-id"] == "r-1"


def test_forwarding_a_credential_is_refused():
    from semcache.config import Settings
    with pytest.raises(ValueError, match="must not pass on authorization"):
        Settings.from_env({"SEMCACHE_FORWARD_HEADERS": "x-request-id, Authorization"})


@pytest.mark.parametrize("header", ["Content-Length", "host", "transfer-encoding", "accept-encoding", "connection",
                                    "content-type"])
def test_forwarding_a_header_semcache_writes_itself_is_refused(header):
    # semcache sends its own body (the fallback's model, stream_options added), so a client's Content-Length was the
    # wrong length; httpx keeps a header it is given over the one it would set.
    from semcache.config import Settings
    with pytest.raises(ValueError, match=f"must not pass on {header.lower()}"):
        Settings.from_env({"SEMCACHE_FORWARD_HEADERS": f"x-request-id,{header}"})


async def test_a_question_asked_again_after_a_miss_is_embedded_once():
    from tests.conftest import completion
    h = Harness()
    h.primary.doc = completion("It is 3", finish="length")        # never stored, so every repeat misses
    for system in ("Shop A", "Shop B", "Shop A"):
        assert (await h.ask(Q, system=system)).headers["x-semcache"] == "miss"
    assert h.primary.calls == 3
    assert h.embedder.calls == 1
    assert h.metric("semcache_embed_cache_total", result="hit") == 2


async def test_the_embedding_cache_keeps_the_most_recent_questions():
    h = Harness(embed_cache_size=2, max_entries=1)
    for q in ("a", "b", "a", "c", "b"):
        await h.ask(q, system=q + "?")                            # a new scope each time: always a miss
    assert h.embedder.calls == 4                                  # a, b, c, then b again (pushed out by c)


async def test_the_embedding_cache_can_be_turned_off():
    h = Harness(embed_cache_size=0)
    for system in ("Shop A", "Shop B"):
        await h.ask(Q, system=system)
    assert h.embedder.calls == 2


async def test_a_failed_embedding_is_not_remembered():
    h = Harness()
    h.embedder.fail = True
    await h.ask(Q)
    h.embedder.fail = False
    await h.ask(Q, system="other")
    assert h.embedder.calls == 2 and h.metric("semcache_embed_cache_total", result="hit") == 0


async def test_a_redis_that_stops_answering_costs_the_timeout_not_the_request():
    """A server that accepts the connection and never replies: the stall redis-py waits on forever without a
    socket timeout."""
    import asyncio
    import time

    from semcache.app import build_store
    from semcache.config import Settings

    async def silent(reader, writer):
        await asyncio.sleep(3600)

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        store = build_store(Settings(store="redis", redis_url=f"redis://127.0.0.1:{port}/0", redis_timeout=0.2))
        h = with_store(store)
        start = time.perf_counter()
        r = await asyncio.wait_for(h.ask(Q), timeout=5)
        assert r.status_code == 200 and r.headers["x-semcache-bypass"] == "store-error"
        assert time.perf_counter() - start < 2
    finally:
        server.close()


async def test_cache_control_max_age_refuses_answers_older_than_the_client_accepts(store_kind):
    h = Harness(store_kind)
    h.store.clock = h.clock
    angles(h)
    await h.ask(Q)
    h.clock.t += 120                                          # the stored answer is now two minutes old
    r = await h.ask(Q, headers={"cache-control": "max-age=300"})
    assert r.headers["x-semcache"] == "exact" and r.headers["x-semcache-age"] == "120"
    r = await h.ask(PARAPHRASE, headers={"cache-control": "max-age=60"})
    assert r.headers["x-semcache"] == "miss"
    r = await h.ask(Q, headers={"cache-control": "max-age=60"})
    assert r.headers["x-semcache"] == "miss"                 # refreshed: the new answer replaces the old
    r = await h.ask(Q, headers={"cache-control": "max-age=60"})
    assert r.headers["x-semcache"] == "exact"
    assert h.metric("semcache_max_age_refused_total") == 2
    assert h.primary.calls == 3


async def test_max_age_zero_asks_the_model_and_stores_the_answer():
    h = Harness()
    await h.ask(Q)
    r = await h.ask(Q, headers={"cache-control": "max-age=0"})
    assert r.headers["x-semcache"] == "miss" and h.primary.calls == 2
    assert (await h.ask(Q)).headers["x-semcache"] == "exact"


def test_max_age_parsing():
    from semcache.lookup import max_age
    assert max_age({"cache-control": "max-age=60"}) == 60
    assert max_age({"cache-control": "private, Max-Age = 5 , foo"}) == 5
    assert max_age({"cache-control": 'max-age="7"'}) == 7
    assert max_age({"cache-control": "s-maxage=60"}) is None
    assert max_age({}) is None


async def test_long_questions_are_matched_exactly_never_by_meaning(store_kind):
    """Two long questions that start with the same pasted text: an embedding server that truncates gives them one
    vector, and the second would be served the first one's answer."""
    h = Harness(store_kind, max_semantic_chars=100)
    doc = "Here is our contract. " * 20
    first, second = doc + "Summarise it.", doc + "Translate it into French."
    h.embedder.set(first, 0.0)
    h.embedder.set(second, 0.0)                          # identical vectors, as after truncation
    assert (await h.ask(first)).headers["x-semcache"] == "miss"
    assert (await h.ask(second)).headers["x-semcache"] == "miss"
    assert h.embedder.calls == 0
    assert (await h.ask(first)).headers["x-semcache"] == "exact"
    assert h.metric("semcache_long_questions_total") == 2
    assert h.primary.calls == 2


async def test_a_short_question_is_never_matched_to_a_long_one(store_kind):
    h = Harness(store_kind, max_semantic_chars=100)
    long_q = "Tell me about returns. " * 10
    h.embedder.set(long_q, 0.0)
    h.embedder.set("Tell me about returns.", 0.0)
    await h.ask(long_q)
    assert (await h.ask("Tell me about returns.")).headers["x-semcache"] == "miss"


def test_readme_metrics_table_documents_every_metric():
    import re
    from pathlib import Path

    from semcache.metrics import Metrics
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    section = readme.split("## Metrics", 1)[1].split("\n## ", 1)[0]
    documented = set(re.findall(r"`(semcache_[a-z_]+)", section))
    exported = {m.name + ("_total" if m.type == "counter" else "") for m in Metrics().registry.collect()}
    assert documented == exported


def test_every_not_stored_reason_is_documented():
    import re
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    row = next(line for line in readme.splitlines() if "`semcache_not_stored_total{reason}`" in line)
    code = "".join(p.read_text() for p in (Path(__file__).resolve().parents[1] / "semcache").glob("*.py"))
    reasons = set(re.findall(r'not_stored\.labels\("([a-z-]+)"\)', code))
    reasons |= set(re.findall(r'return "([a-z-]+)"\n', code.split("def storable", 1)[1].split("def build", 1)[0]))
    reasons |= {"incomplete-stream"}
    assert "bad-json" in reasons
    for r in reasons:
        assert f"`{r}`" in row, r


async def test_request_seconds_by_result_and_the_running_version():
    import semcache
    h = Harness()
    h.primary.delay = 0.05
    await h.ask(Q)                                                   # miss: waits for the model
    await h.ask(Q)                                                   # exact hit
    await h.ask(Q, stream=False, temperature=1.5)                    # bypass
    await h.http.post("/v1/chat/completions", content=b"{not json")  # rejected
    count = lambda r: h.metric("semcache_request_seconds_count", result=r)   # noqa: E731
    assert [count(r) for r in ("miss", "exact", "bypass", "rejected")] == [1, 1, 1, 1]
    assert h.metric("semcache_request_seconds_sum", result="miss") >= 0.05
    assert h.metric("semcache_request_seconds_sum", result="exact") < 0.05
    assert h.metric("semcache_build_info", version=semcache.__version__) == 1


async def test_a_body_that_is_not_json_is_counted_as_rejected_with_openais_error_type():
    h = Harness()
    for raw in (b"{not json", b"[1, 2]"):
        r = await h.http.post("/v1/chat/completions", content=raw)
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "invalid_request_error"   # what the OpenAI SDKs and clients look for
    assert h.metric("semcache_rejected_total", reason="bad-json") == 2


def test_the_readme_names_every_rejection_reason():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    reasons = set(re.findall(r'm\.rejected\.labels\("([^"]+)"\)', (root / "semcache/app.py").read_text()))
    row = next(line for line in (root / "README.md").read_text().splitlines()
               if line.startswith("| `semcache_rejected_total"))
    assert reasons == {"unauthorized", "too-large", "bad-json"}
    assert all(f"`{r}`" in row for r in reasons)


@pytest.mark.parametrize("raw", [
    b'{"model":"m","temperature":0,"top_p":1e999,"messages":[{"role":"user","content":"hi"}]}',
    b'{"model":"m","temperature":0,"messages":[{"role":"user","content":"hi \\ud83d"}]}',
    b"[" * 200_000,
], ids=["number-past-a-float", "half-an-emoji", "nested-too-deep"])
async def test_a_body_that_cannot_be_sent_on_is_refused_with_a_400(raw):
    """Python's JSON reader takes 1e999 (as infinity) and half of a surrogate pair, and the model's client refuses to
    write either, so each was a 500; so was the RecursionError of a deeply nested body."""
    h = Harness()
    r = await h.http.post("/v1/chat/completions", content=raw)
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"
    assert h.primary.calls == 0 and h.embedder.calls == 0
    assert h.metric("semcache_rejected_total", reason="bad-json") == 1


async def test_a_temperature_too_big_for_a_float_goes_to_the_model_not_a_500():
    h = Harness()
    r = await h.ask(Q, temperature=10 ** 400)          # a whole number has no limit in JSON, nor in Python
    assert r.status_code == 200 and r.headers["x-semcache-bypass"] == "invalid-temperature"


@pytest.mark.parametrize("options", ["yes", [1], 5])
async def test_stream_options_that_are_not_an_object_go_to_the_model_to_refuse(options):
    h = Harness()
    h.primary.status = 400
    r = await h.ask(Q, stream=True, stream_options=options)
    assert r.status_code == 400 and r.headers["x-semcache"] == "bypass"
    assert r.headers["x-semcache-bypass"] == "invalid-stream-options"
    assert h.primary.bodies[-1]["stream_options"] == options      # as sent, for the model to judge


async def test_no_cache_counts_on_any_cache_control_line():
    """A header may be sent on several lines, one directive each (RFC 9110 5.3); only the first was read."""
    h = Harness()
    await h.ask(Q)
    r = await h.ask(Q, headers=[("cache-control", "no-transform"), ("cache-control", "no-cache")])
    assert r.headers["x-semcache-bypass"] == "no-cache-header"
    r = await h.ask(Q, headers=[("cache-control", "no-transform"), ("cache-control", "max-age=0")])
    assert r.headers["x-semcache"] == "miss" and h.primary.calls == 3


async def test_forwarded_headers_keep_every_line_and_any_byte():
    """tracestate may come on several lines, and the second was dropped; a request id with a byte outside ASCII was
    a 500, because httpx writes a text value as ASCII."""
    h = Harness()
    r = await h.ask(Q, headers=[("tracestate", "a=1"), ("tracestate", "b=2"),
                                (b"x-request-id", "caf\u00e9".encode("latin-1"))])
    assert r.status_code == 200
    got = {k.lower(): v for k, v in h.primary.headers[-1].raw if k.lower() in (b"tracestate", b"x-request-id")}
    assert got == {b"tracestate": b"a=1, b=2", b"x-request-id": b"caf\xe9"}


@pytest.mark.parametrize("doc", [
    {"choices": ["It is 30 days."]},
    {"choices": {"0": {"finish_reason": "stop"}}},
    {"choices": [{"finish_reason": "stop"}]},
    {"choices": [{"finish_reason": "stop", "message": "It is 30 days."}]},
    {**completion(), "score": float("nan")},
    completion("It is 30 days \ud83d"),
], ids=["choice-is-text", "choices-is-an-object", "no-message", "message-is-text", "nan", "half-an-emoji"])
async def test_an_answer_of_the_wrong_shape_is_passed_on_and_not_stored(doc, monkeypatch):
    """The model answered 200, so the client gets what it said. Reading the first ones for the cache raised, a 500
    in place of the answer; the last two were stored, and then every hit on them was the 500."""
    raw = json.dumps(doc).encode()

    async def handler(self, request):
        return httpx.Response(200, headers={"content-type": "application/json"}, content=raw)

    monkeypatch.setattr(FakeModel, "handler", handler)
    h = Harness()
    for _ in range(2):
        r = await h.ask(Q)
        assert r.status_code == 200 and r.headers["x-semcache"] == "miss" and r.content == raw
    assert h.metric("semcache_not_stored_total", reason="bad-json") == 2


async def test_a_usage_that_is_not_counts_does_not_break_the_hit():
    for usage in ([7], {"completion_tokens": "seven"}, {"completion_tokens": -7}):
        h = Harness()
        h.primary.doc = {**completion(), "usage": usage}
        await h.ask(Q)
        assert (await h.ask(Q)).headers["x-semcache"] == "exact"
        assert h.metric("semcache_tokens_saved_total") == 0


async def test_the_breaker_gauge_stays_1_until_a_trial_succeeds():
    """The alerts want it at 1 for a minute or two on end, longer than the 30 s reset: read as 0 while half-open, a
    model server that is down looked fine from the reset until the next trial had failed."""
    h = Harness()
    h.primary.raise_error = True

    async def gauge():
        await h.http.get("/metrics")
        return h.metric("semcache_breaker_open", upstream="primary")

    assert await gauge() == 0
    for i in range(3):
        await h.ask(f"q{i}")
    assert await gauge() == 1
    h.clock.t += 31                              # half-open: nothing has shown that the server is back
    assert await gauge() == 1
    await h.ask("a trial that fails")
    assert await gauge() == 1
    h.primary.raise_error = False
    h.clock.t += 31
    await h.ask("a trial that succeeds")
    assert await gauge() == 0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [501, 524, 529])
async def test_any_5xx_goes_to_the_fallback_and_counts_for_the_breaker(status, stream):
    """524 is Cloudflare's timeout and 529 an overloaded server; only 500, 502, 503 and 504 were taken as failures,
    and the others as proof that the server was well."""
    h = Harness(fallback=True)
    h.primary.status = status
    for i in range(4):
        r = await h.ask(f"q{i}", stream=stream)
        assert r.status_code == 200 and r.headers["x-semcache-upstream"] == "fallback"
    assert h.primary.calls == 3                  # and then its breaker was open


async def test_the_models_retry_after_reaches_the_client():
    from semcache.app import create_app
    from semcache.breaker import CircuitBreaker
    from semcache.upstream import Target, Upstream

    async def busy(request):
        return httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}})

    h = Harness()
    client = httpx.AsyncClient(transport=httpx.MockTransport(busy), base_url="http://model")
    up = Upstream([Target("primary", client, CircuitBreaker(9, 30.0, h.clock))])
    app = create_app(h.settings, embedder=h.embedder, store=h.store, upstream=up, metrics=h.metrics)
    h.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://semcache")
    for fields in ({}, {"stream": True}, {"temperature": 1}, {"temperature": 1, "stream": True}):
        r = await h.ask(Q, **fields)
        assert r.status_code == 429 and r.headers["retry-after"] == "7", fields


async def test_retry_after_is_the_time_left_until_a_server_is_tried_again():
    h = Harness(fallback=True)
    h.primary.status = 503
    for i in range(3):
        await h.ask(f"q{i}")            # the primary's breaker opens; the fallback answers
    h.clock.t += 20.5
    h.fallback.status = 503
    for i in range(3):
        await h.ask(f"r{i}")
    assert (await h.ask("q-after")).headers["retry-after"] == "10"   # 9.5 s until the primary's trial, not 30


async def test_retry_after_is_never_zero():
    """A reset time under a second was sent as 0: every client told to try again at once."""
    h = Harness(breaker_reset_seconds=0.5)
    h.primary.status = 503
    for i in range(3):
        await h.ask(f"q{i}")
    assert (await h.ask("q-after")).headers["retry-after"] == "1"


async def test_a_503_with_every_breaker_open_says_what_the_cache_did():
    """ "Every response says what happened", but the 503 semcache answers itself carried no x-semcache: it was timed
    as "rejected" in semcache_request_seconds while semcache_requests_total counted it as a miss or a bypass, and
    its access log line had no result."""
    h = Harness()
    h.primary.raise_error = True
    for i in range(3):
        await h.ask(f"q{i}")
    for fields, result, reason in (({}, "miss", None), ({"stream": True}, "miss", None),
                                   ({"temperature": 1}, "bypass", "temperature")):
        r = await h.ask("q-after", **fields)
        assert r.status_code == 503 and r.headers["retry-after"] == "30"
        assert r.headers["x-semcache"] == result and r.headers.get("x-semcache-bypass") == reason, fields
    for result in ("miss", "bypass"):
        assert (h.metric("semcache_request_seconds_count", result=result)
                == h.metric("semcache_requests_total", result=result)), result
    assert h.metric("semcache_request_seconds_count", result="rejected") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_a_redirect_from_the_model_server_is_not_counted_as_ok(stream):
    """A gateway that answers http with a redirect to https: every plain request got the 308 back while
    semcache_upstream_requests_total counted the call as ok (a streamed one was counted by its status)."""
    h = Harness()
    h.primary.status = 308
    r = await h.ask(Q, stream=stream)
    assert r.status_code == 308 and r.headers["x-semcache-upstream"] == "primary"
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="308") == 1
    assert h.metric("semcache_upstream_requests_total", upstream="primary", outcome="ok") == 0


@pytest.mark.parametrize("stream", [False, True])
async def test_an_answer_from_a_fallback_that_runs_another_model_is_not_stored(stream):
    # The scope holds the model the request named, so a small model's answer was served as the big model's for an hour
    # after the outage that made the fallback answer.
    h = Harness(fallback=True)          # its fallback is sent model "small-model"
    h.primary.status = 503
    r = await h.ask("a", stream=stream)
    assert (r.status_code, r.headers["x-semcache-upstream"]) == (200, "fallback")
    assert await h.store.size() == 0
    assert h.metric("semcache_not_stored_total", reason="fallback-model") == 1
    h.primary.status = 200
    r = await h.ask("a", stream=stream)
    assert (r.headers["x-semcache"], r.headers["x-semcache-upstream"]) == ("miss", "primary")
    assert (await h.ask("a")).headers["x-semcache"] == "exact"


@pytest.mark.parametrize("stream", [False, True])
async def test_an_answer_from_a_fallback_that_runs_the_same_model_is_stored(stream):
    h = Harness(fallback=True)
    h.primary.status = 503
    await h.ask("a", stream=stream, model="small-model")
    assert (await h.ask("a", model="small-model")).headers["x-semcache"] == "exact"
