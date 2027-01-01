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


def test_n_null_is_one_answer_and_shares_the_key_of_n_1():
    from semcache.keys import bypass_reason
    assert bypass_reason(body("Q", n=None), 0.0, {}) is None
    assert bypass_reason(body("Q", n=2), 0.0, {}) == "n"
    assert cache_key(body("Q", n=None)) == cache_key(body("Q", n=1)) == cache_key(body("Q"))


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


def test_a_trial_that_never_reports_is_given_up_after_a_reset_period():
    clock = Clock()
    b = CircuitBreaker(failures=1, reset_after=10, clock=clock)
    b.failure()
    clock.t += 10
    assert b.allow()          # the trial; its caller is cancelled and never reports success or failure
    clock.t += 9
    assert not b.allow()      # still waiting on it
    clock.t += 1
    assert b.allow()          # given up: a new trial goes through instead of the upstream being skipped for good
    b.success()
    assert b.state == "closed"


def test_the_readme_says_a_lost_trial_is_given_up():
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "a trial whose client hung up before the answer is given up after another reset period" in readme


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


@pytest.mark.parametrize("env,message", [
    ({"SEMCACHE_TTL_SECONDS": "1h"}, "SEMCACHE_TTL_SECONDS must be a whole number, got '1h'"),
    ({"SEMCACHE_TTL_SECONDS": "0"}, "SEMCACHE_TTL_SECONDS must be above 0"),
    ({"SEMCACHE_MAX_ENTRIES": "-1"}, "SEMCACHE_MAX_ENTRIES must be above 0"),
    ({"SEMCACHE_BREAKER_FAILURES": "0"}, "SEMCACHE_BREAKER_FAILURES must be above 0"),
    ({"SEMCACHE_EMBED_TIMEOUT": "0"}, "SEMCACHE_EMBED_TIMEOUT must be above 0"),
    ({"SEMCACHE_MAX_TEMPERATURE": "-0.1"}, "SEMCACHE_MAX_TEMPERATURE must be 0 or more"),
    ({"SEMCACHE_UPSTREAM_URL": "localhost:8000"}, "SEMCACHE_UPSTREAM_URL must start with http:// or https://"),
    ({"SEMCACHE_THRESHOLD": "high"}, "SEMCACHE_THRESHOLD must be a number, got 'high'"),
    # the OpenAI SDKs' base URL ends in /v1; semcache adds /v1/chat/completions itself, so every call went to
    # /v1/v1/chat/completions and the model server answered 404
    ({"SEMCACHE_UPSTREAM_URL": "http://vllm:8000/v1"}, "SEMCACHE_UPSTREAM_URL must not end in /v1"),
    ({"SEMCACHE_EMBED_URL": "http://embed:8000/v1/"}, "SEMCACHE_EMBED_URL must not end in /v1"),
    ({"SEMCACHE_FALLBACK_URL": "https://api.example.com/V1"}, "SEMCACHE_FALLBACK_URL must not end in /v1"),
    ({"SEMCACHE_FALLBACK_MODEL": "qwen3-1.7b"}, "SEMCACHE_FALLBACK_MODEL is set but SEMCACHE_FALLBACK_URL is not"),
    ({"SEMCACHE_FALLBACK_API_KEY": "k"}, "SEMCACHE_FALLBACK_API_KEY is set but SEMCACHE_FALLBACK_URL is not"),
])
def test_bad_settings_name_the_variable_to_fix(env, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace("+", r"\+")):
        Settings.from_env(env)


def test_settings_tolerate_surrounding_spaces():
    assert Settings.from_env({"SEMCACHE_TTL_SECONDS": " 60 "}).ttl_seconds == 60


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


@pytest.mark.parametrize("field,value", [
    ("chat_template_kwargs", {"enable_thinking": False}),   # vLLM: Qwen3 answers without its reasoning
    ("top_k", 1), ("min_p", 0.1), ("repetition_penalty", 1.2), ("structured_outputs", {"choice": ["yes", "no"]}),
    ("reasoning_effort", "low"), ("logprobs", True), ("seed", 7),
])
def test_any_field_not_known_to_be_harmless_is_part_of_the_scope(field, value):
    base = body("Q", temperature=0.5)
    assert cache_key(base).scope != cache_key({**base, field: value}).scope


@pytest.mark.parametrize("field,value", [
    ("user", "alice"), ("metadata", {"trace": "1"}), ("stream_options", {"include_usage": True}), ("n", 1),
    ("service_tier", "auto"), ("prompt_cache_key", "k"), ("store", False),
])
def test_fields_that_do_not_change_the_answer_stay_out_of_the_scope(field, value):
    assert cache_key(body("Q")).scope == cache_key(body("Q", **{field: value})).scope


def test_the_seed_does_not_matter_when_decoding_is_greedy():
    assert cache_key(body("Q", seed=1)).scope == cache_key(body("Q", seed=2)).scope
    assert cache_key(body("Q", temperature=0.5, seed=1)).scope != cache_key(body("Q", temperature=0.5, seed=2)).scope


def test_a_whole_number_written_with_a_point_is_the_same_setting():
    # Python clients send temperature 0.0 where JavaScript ones send 0: one JSON number, but two scopes, so the two
    # never shared an answer.
    floats = body("Q", temperature=0.0, top_p=1.0, max_tokens=100.0, presence_penalty=-0.0)
    ints = body("Q", temperature=0, top_p=1, max_tokens=100, presence_penalty=0)
    assert cache_key(floats) == cache_key(ints)
    assert cache_key(body("Q", top_p=0.9)).scope != cache_key(body("Q", top_p=1)).scope
    assert cache_key(body("Q", logprobs=True)).scope != cache_key(body("Q", logprobs=1)).scope   # true is not 1


def test_readme_lists_the_fields_left_out_of_the_scope():
    from pathlib import Path

    from semcache.keys import IGNORED_FIELDS
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    section = readme.split("**Scope** is", 1)[1].split("\n\n", 1)[0]
    for f in ("user", "metadata", "stream_options", "service_tier", "store", "prompt_cache_key"):
        assert f in IGNORED_FIELDS and f"`{f}`" in section
    assert "`n: 1`" in section and "`seed` when\n`temperature` is 0" in section
    for f in ("top_k", "chat_template_kwargs", "reasoning_effort"):
        assert f not in IGNORED_FIELDS and f"`{f}`" in section


def test_text_of_content():
    from semcache.keys import text_of
    assert text_of("hi") == "hi"
    assert text_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"
    assert text_of([{"type": "text", "text": "a"}, {"type": "input_audio", "input_audio": {}}]) is None
    assert text_of([]) is None and text_of(None) is None and text_of([{"type": "text"}]) is None


def test_a_misspelt_setting_is_reported_but_kubernetes_service_variables_are_not():
    from semcache.config import unknown_variables
    env = {"SEMCACHE_TRESHOLD": "0.9", "SEMCACHE_THRESHOLD": "0.9", "SEMCACHE_TEST_REDIS_URL": "redis://x",
           "SEMCACHE_PORT": "tcp://10.0.0.1:8080", "SEMCACHE_SERVICE_HOST": "10.0.0.1",
           "SEMCACHE_SERVICE_PORT": "8080", "SEMCACHE_SERVICE_PORT_HTTP": "8080",
           "SEMCACHE_PORT_8080_TCP": "tcp://10.0.0.1:8080", "SEMCACHE_PORT_8080_TCP_ADDR": "10.0.0.1",
           "SEMCACHE_PORT_8080_TCP_PORT": "8080", "SEMCACHE_PORT_8080_TCP_PROTO": "tcp", "OTHER": "x",
           # a Service named semcache-redis, as deploy/redis.yaml makes (found by the kind test)
           "SEMCACHE_REDIS_PORT": "tcp://10.0.0.2:6379", "SEMCACHE_REDIS_SERVICE_HOST": "10.0.0.2",
           "SEMCACHE_REDIS_SERVICE_PORT_REDIS": "6379", "SEMCACHE_REDIS_PORT_6379_TCP_ADDR": "10.0.0.2",
           "SEMCACHE_REDIS_TIMEOUT_TYPO": "1"}
    assert unknown_variables(env) == ["SEMCACHE_REDIS_TIMEOUT_TYPO", "SEMCACHE_TRESHOLD"]


def test_no_setting_collides_with_a_kubernetes_service_variable():
    from dataclasses import fields

    from semcache.config import _SERVICE_LINKS
    for f in fields(Settings):
        assert not _SERVICE_LINKS.match("SEMCACHE_" + f.name.upper()), f.name


async def test_each_server_gets_its_own_bearer_token():
    import httpx

    from semcache.app import build_upstream
    from semcache.embed import OpenAIEmbedder
    from semcache.metrics import Metrics
    s = Settings(upstream_url="http://model", fallback_url="http://small", upstream_api_key="sk-primary",
                 fallback_api_key="sk-fallback")
    up = build_upstream(s, Metrics())
    assert [t.client.headers.get("authorization") for t in up.targets] == ["Bearer sk-primary", "Bearer sk-fallback"]
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})

    e = OpenAIEmbedder("http://embed", "m", 1.0, api_key="sk-embed")
    e.client._transport = httpx.MockTransport(handler)
    await e.embed("q")
    assert seen == ["Bearer sk-embed"]
    assert "authorization" not in build_upstream(Settings(), Metrics()).targets[0].client.headers


def test_keys_never_appear_in_the_settings_repr():
    s = Settings(upstream_api_key="sk-secret-1", fallback_api_key="sk-secret-2", embed_api_key="sk-secret-3")
    assert "sk-secret" not in repr(s)


@pytest.mark.parametrize("respond,outcome", [
    (lambda req: __import__("httpx").Response(200, json={"data": [{"embedding": [1.0, 0.0]}]}), "ok"),
    (lambda req: __import__("httpx").Response(503, text="busy"), "status-503"),
    (lambda req: __import__("httpx").Response(200, json={"data": []}), "bad-response"),
    (lambda req: __import__("httpx").Response(200, json={"data": [{"embedding": [0.0, 0.0]}]}), "bad-response"),
    ("timeout", "timeout"),
    ("connect", "connect"),
])
async def test_each_embedding_call_reports_its_time_and_outcome(respond, outcome):
    import httpx

    from semcache.embed import OpenAIEmbedder

    def handler(request):
        if respond == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if respond == "connect":
            raise httpx.ConnectError("refused", request=request)
        return respond(request)

    seen = []
    e = OpenAIEmbedder("http://embed", "m", 1.0, on_call=lambda sec, out: seen.append((sec >= 0, out)))
    e.client._transport = httpx.MockTransport(handler)
    if outcome == "ok":
        await e.embed("q")
    else:
        with pytest.raises(EmbedError):
            await e.embed("q")
    assert seen == [(True, outcome)]


async def test_an_entry_records_its_model_and_partition(store_kind):
    store = make_store(store_kind)
    k = cache_key(body("Q", model="qwen3-8b"), "e", partition="shop-a")
    await store.put(k, unit([1.0, 0.0]), {"choices": []})
    e = await store.get(k.exact)
    assert (e.model, e.partition) == ("qwen3-8b", "shop-a")


async def test_a_redis_entry_written_before_models_were_recorded_still_reads():
    import json
    store = make_store("redis")
    old = {"scope": "s", "question": "q", "response": {"choices": []}, "created": store.clock()}
    await store.r.set(store._ek("x"), json.dumps(old))
    e = await store.get("x")
    assert e.question == "q" and (e.model, e.partition) == ("", "")


async def test_the_redis_password_can_come_from_its_own_variable():
    from semcache.app import build_store
    s = Settings.from_env({"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": "redis://redis:6379/0",
                           "SEMCACHE_REDIS_PASSWORD": "hunter2"})
    store = build_store(s)
    assert store.r.connection_pool.connection_kwargs["password"] == "hunter2"
    assert "hunter2" not in repr(s)
    assert "password" not in build_store(Settings(store="redis")).r.connection_pool.connection_kwargs



async def test_the_memory_store_finds_the_same_answers_as_brute_force_through_adds_and_removals():
    """Random puts, overwrites and evictions in a few scopes; after each step the search must agree with a scan of
    every live entry. Exercises the growing matrix, its dead rows and its compaction."""
    from semcache.keys import CacheKey
    from semcache.store import MemoryStore
    rng = np.random.default_rng(7)
    store = MemoryStore(ttl=10**9, max_entries=150, clock=Clock())
    for _ in range(600):
        scope = f"s{rng.integers(3)}"
        q = f"q{rng.integers(250)}"
        key = CacheKey(scope=scope, exact=f"{scope}/{q}", question=q)
        await store.put(key, unit(rng.standard_normal(8)), {"q": q})
        probe = unit(rng.standard_normal(8))
        found = await store.search(scope, probe)
        live = [(k, float(store.vectors[k] @ probe)) for k, e in store.entries.items() if e.scope == scope]
        best = max(live, key=lambda kv: kv[1])
        assert found[0].question == store.entries[best[0]].question and found[1] == pytest.approx(best[1], abs=1e-5)
    for rows in store.scopes.values():
        assert len(rows) == sum(1 for k in rows.keys if k is not None)
        assert rows.dead * 2 <= len(rows.keys)


def test_rows_grow_and_compact():
    from semcache.store import _Rows
    r = _Rows(2)
    for i in range(40):
        r.add(f"k{i}", np.array([1.0, float(i)], dtype=np.float32))
    assert len(r.m) == 64 and len(r) == 40
    for i in range(20):
        r.remove(f"k{i}")
    assert r.dead == 20 and len(r.keys) == 40          # half dead: not yet compacted
    r.remove("k20")
    assert r.dead == 0 and r.keys == [f"k{i}" for i in range(21, 40)]
    m, keys = r.view()
    assert m[0, 1] == 21.0 and keys[0] == "k21"
    r.remove("missing")                                  # not there: nothing happens
    assert len(r) == 19


async def test_the_memory_store_lets_go_of_expired_answers_and_does_not_count_them():
    """An expired answer stayed in memory, its vector in the scope's matrix, until it was asked for again or
    SEMCACHE_MAX_ENTRIES pushed it out, and semcache_entries and /admin/stats counted it as held: after a quiet hour
    the gauge still showed every answer of the hour before."""
    from semcache.keys import CacheKey
    from semcache.store import MemoryStore
    clock = Clock()
    store = MemoryStore(ttl=60, max_entries=1000, clock=clock)
    for i in range(3):
        await store.put(CacheKey(scope="s", exact=f"old{i}", question=f"q{i}"), unit([1.0, float(i)]), {"i": i})
    assert await store.size() == 3
    clock.t += 61
    assert await store.size() == 0
    await store.put(CacheKey(scope="t", exact="new", question="n"), unit([0.0, 1.0]), {"i": 9})
    assert list(store.entries) == ["new"] and list(store.vectors) == ["new"] and list(store.scopes) == ["t"]
    assert await store.size() == 1


async def test_a_vector_set_search_looks_past_answers_that_expired():
    """Redis expires an answer's string but not its vector, so VSIM's closest five can all be dead. The search
    removed them and returned nothing, though a live answer above the threshold sat just behind them: a miss, and
    a model call, for every such request until the dead were gone."""
    import json

    from semcache.store import RedisStore

    class VectorSetOnly:
        """Just enough of a Redis 8 client: VSIM over a fixed ranking, VREM, GET."""

        def __init__(self, ranked, live):
            self.ranked, self.strings = list(ranked), {f"p:e:{k}": json.dumps(v) for k, v in live.items()}

        async def execute_command(self, cmd, key, *args):
            if cmd == "VSIM":
                count = args[args.index("COUNT") + 1]
                return [x for pair in self.ranked[:count] for x in pair]
            if cmd == "VREM":
                self.ranked = [p for p in self.ranked if p[0].decode() != args[0]]
                return 1
            raise AssertionError(cmd)

        async def get(self, k):
            return self.strings.get(k)

    doc = {"scope": "s", "question": "q-live", "response": {"ok": 1}, "created": 1000.0}
    ranked = [(f"dead{i}".encode(), 0.99 - i / 1000) for i in range(7)] + [(b"live", 0.985)]
    store = RedisStore(VectorSetOnly(ranked, {"live": doc}), ttl=3600, prefix="p", clock=lambda: 1000.0)
    found = await store.search("s", np.zeros(4, dtype=np.float32))
    assert found is not None and found[0].question == "q-live"
    assert found[1] == pytest.approx(2 * 0.985 - 1)
    assert [e for e, _ in store.r.ranked] == [b"live"]          # the dead were removed on the way


async def test_a_shorter_ttl_holds_for_the_answers_redis_already_has():
    """Redis lets go of an answer after the TTL it was written with. With SEMCACHE_TTL_SECONDS lowered from a day to
    ten minutes, semcache went on serving answers up to a day old."""
    import json

    from semcache.store import RedisStore

    class Strings:
        """One answer, written 700 seconds before the clock below, that Redis would keep for a day."""

        def __init__(self):
            self.removed = []

        async def get(self, _k):
            return json.dumps({"scope": "s", "question": "q", "response": {"ok": 1}, "created": 1000.0})

        async def mget(self, keys):
            return [await self.get(k) for k in keys]

        async def scan_iter(self, match, count):
            yield b"p:e:x"

        async def execute_command(self, cmd, _key, *args):
            if cmd == "VREM":
                self.removed.append(args[0])
            return [b"x", 1.0] if cmd == "VSIM" else None

    for ttl, live in ((600, False), (700, False), (701, True), (86400, True)):
        r = Strings()
        store = RedisStore(r, ttl=ttl, prefix="p", clock=lambda: 1700.0)
        assert (await store.get("x") is not None) == live, ttl
        assert (await store.search("s", np.zeros(4, dtype=np.float32)) is not None) == live, ttl
        assert [k async for k, _, _ in store.items()] == (["x"] if live else []), ttl
        assert r.removed == ([] if live else ["x"]), ttl


def test_the_name_on_the_question_is_part_of_the_scope():
    """OpenAI's messages take a name, which the model reads: "What is my name?" from Alice is not Bob's question."""
    def key(**extra):
        b = body("What is my name?")
        b["messages"][-1].update(extra)
        return cache_key(b)

    assert key(name="alice").exact != key(name="bob").exact
    assert key(name="alice").space != key(name="bob").space          # nor by meaning
    assert key(name="alice").exact != key().exact
    assert key(name=None) == key()


def test_a_late_failure_does_not_keep_an_open_breaker_open_longer():
    """Requests sent before the breaker opened go on failing after it: each one started the reset time again, so a
    server that 100 requests were waiting on was skipped until long after the last of them had timed out."""
    clock = Clock()
    b = CircuitBreaker(2, 30, clock)
    b.failure()
    b.failure()
    assert b.state == "open"
    clock.t += 20
    b.failure()                                  # sent before the breaker opened, timed out now
    clock.t += 10
    assert b.allow()                             # 30 s after it opened: the trial
    b.failure()
    assert b.state == "open" and not b.allow()   # the trial failed: another 30 s
    clock.t += 30
    assert b.allow()


async def test_a_cookie_the_gateway_sets_is_not_sent_with_the_next_callers_request():
    # A load balancer in front of the model sets one to keep a client on one replica. semcache is every client at
    # once: with the cookie kept, all of its requests went to the replica that answered the first.
    import httpx

    from semcache.app import build_upstream
    from semcache.metrics import Metrics
    seen = []

    def gateway(request):
        seen.append(request.headers.get("cookie"))
        return httpx.Response(200, headers={"set-cookie": "route=replica-1; Path=/"}, json={"choices": []})

    up = build_upstream(Settings(upstream_url="http://gateway.example"), Metrics())
    up.targets[0].client._transport = httpx.MockTransport(gateway)
    for _ in range(2):
        await up.chat({"model": "m", "messages": []})
    assert seen == [None, None]
