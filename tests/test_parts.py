import asyncio

import numpy as np
import pytest

from semcache.breaker import CircuitBreaker
from semcache.config import Settings
from semcache.embed import EmbedError, unit
from semcache.keys import cache_key
from semcache.singleflight import SingleFlight
from tests.conftest import Clock, Harness, make_store


def body(question, system="s", **fields):
    return {"model": "m", "temperature": 0, "messages": [{"role": "system", "content": system},
                                                         {"role": "user", "content": question}], **fields}


def test_keys_ignore_fields_that_do_not_change_the_answer():
    a = cache_key(body("Q", user="alice", metadata={"x": 1}))
    b = cache_key(body("Q", user="bob"))
    assert a == b


def test_keys_separate_scope_from_question():
    a, b = cache_key(body("Q1")), cache_key(body("Q2"))
    assert a.scope == b.scope and a.exact != b.exact
    c = cache_key(body("Q1", system="other"))
    assert c.scope != a.scope


def test_breaker_states():
    clock = Clock()
    b = CircuitBreaker(failures=2, reset_after=10, clock=clock)
    b.failure()
    assert b.state == "closed" and b.allow()
    b.failure()
    assert b.state == "open" and not b.allow()
    clock.t += 10
    assert b.state == "half-open"
    assert b.allow() and not b.allow()   # one trial at a time
    b.failure()                           # the trial failed: open again, for a full reset period
    assert b.state == "open"
    clock.t += 10
    assert b.allow()
    b.success()
    assert b.state == "closed" and b.count == 0


def test_a_success_resets_the_failure_count():
    b = CircuitBreaker(failures=3, reset_after=10, clock=Clock())
    b.failure(), b.failure(), b.success(), b.failure(), b.failure()
    assert b.state == "closed"


async def test_a_caller_that_disconnects_does_not_cancel_the_call_others_wait_on():
    sf, calls = SingleFlight(), []

    async def slow():
        calls.append(1)
        await asyncio.sleep(0.05)
        return "answer"

    leader = asyncio.create_task(sf.do("k", slow))
    await asyncio.sleep(0.01)
    follower = asyncio.create_task(sf.do("k", slow))
    await asyncio.sleep(0.01)
    leader.cancel()
    assert await follower == ("answer", True)
    assert calls == [1]
    assert sf.in_flight() == 0


def test_unit_rejects_bad_embeddings():
    assert np.linalg.norm(unit([3.0, 4.0])) == pytest.approx(1.0)
    for bad in ([0.0, 0.0], [float("nan"), 1.0], []):
        with pytest.raises(EmbedError):
            unit(bad)


def test_settings_from_env():
    s = Settings.from_env({"SEMCACHE_THRESHOLD": "0.9", "SEMCACHE_STORE": "redis", "SEMCACHE_TTL_SECONDS": "60"})
    assert (s.threshold, s.store, s.ttl_seconds) == (0.9, "redis", 60)
    with pytest.raises(ValueError):
        Settings.from_env({"SEMCACHE_THRESHOLD": "1.5"})
    with pytest.raises(ValueError):
        Settings.from_env({"SEMCACHE_STORE": "memcached"})


async def test_search_returns_the_closest_live_entry(store_kind):
    store = make_store(store_kind)
    k1, k2 = cache_key(body("a")), cache_key(body("b"))
    await store.put(k1, unit([1.0, 0.0, 0.0]), {"answer": "a"})
    await store.put(k2, unit([0.8, 0.6, 0.0]), {"answer": "b"})
    entry, score = await store.search(k1.scope, unit([0.9, 0.44, 0.0]))
    assert entry.response == {"answer": "b"}
    assert score == pytest.approx(float(unit([0.9, 0.44, 0.0]) @ unit([0.8, 0.6, 0.0])), abs=1e-5)
    assert await store.search(cache_key(body("a", system="other")).scope, unit([1.0, 0.0, 0.0])) is None


async def test_the_redis_store_is_shared_by_replicas():
    one = Harness("redis")
    two = Harness("redis")
    two.store.prefix = one.store.prefix   # two proxies, one Redis
    await one.ask("Where is my order?")
    r = await two.ask("Where is my order?")
    assert r.headers["x-semcache"] == "exact"
    assert two.primary.calls == 0


async def test_the_redis_store_drops_a_vector_whose_answer_expired():
    store = make_store("redis")
    k = cache_key(body("a"))
    await store.put(k, unit([1.0, 0.0]), {"answer": "a"})
    await store.r.delete(store._ek(k.exact))          # what the TTL does
    assert await store.search(k.scope, unit([1.0, 0.0])) is None
    assert await store.r.execute_command("VCARD", store._vk(k.scope)) == 0


async def test_a_redis_scope_set_expires_with_its_answers():
    store = make_store("redis", ttl=120)
    k = cache_key(body("a"))
    await store.put(k, unit([1.0, 0.0]), {"answer": "a"})
    assert 0 < await store.r.ttl(store._vk(k.scope)) <= 120
    assert 0 < await store.r.ttl(store._ek(k.exact)) <= 120


def test_the_embedding_model_names_the_vector_space_but_not_the_exact_key():
    a, b = cache_key(body("Q"), "all-minilm"), cache_key(body("Q"), "nomic-embed-text")
    assert a.exact == b.exact and a.scope == b.scope
    assert a.space != b.space


async def test_switching_embedding_model_does_not_mix_vector_lengths(store_kind):
    """Before the space carried the model, a 768-dimension question searched a set of 384-dimension vectors: Redis
    refused the VSIM and the memory store could not stack the matrix."""
    store = make_store(store_kind)
    small, big = cache_key(body("Q"), "all-minilm"), cache_key(body("Q2"), "nomic-embed-text")
    await store.put(small, unit(np.ones(384)), {"choices": []})
    assert await store.search(big.space, unit(np.ones(768))) is None
    await store.put(big, unit(np.ones(768)), {"choices": []})
    entry, score = await store.search(big.space, unit(np.ones(768)))
    assert entry.question == "Q2" and score == pytest.approx(1.0, abs=1e-4)
    assert await store.get(small.exact) is not None     # exact answers survive the switch
