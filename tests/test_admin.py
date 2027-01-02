from tests.conftest import Harness

Q = "How long do I have to return an item?"
ADMIN = {"authorization": "Bearer admin-secret"}


async def test_the_admin_api_does_not_exist_without_a_token():
    h = Harness()
    assert (await h.http.get("/admin/stats", headers=ADMIN)).status_code == 404


async def test_the_admin_api_needs_the_token():
    h = Harness(admin_token="admin-secret")
    for headers in ({}, {"authorization": "Bearer wrong"}, {"authorization": "admin-secret"}):
        assert (await h.http.get("/admin/stats", headers=headers)).status_code == 401


async def test_a_client_key_is_not_an_admin_token(tmp_path):
    keys = tmp_path / "keys"
    keys.write_text("shop-a:sk-aaa\n")
    h = Harness(admin_token="admin-secret", api_keys_file=str(keys))
    assert (await h.http.get("/admin/stats", headers={"authorization": "Bearer sk-aaa"})).status_code == 401


async def test_stats(store_kind):
    h = Harness(store_kind, admin_token="admin-secret", guard="numbers")
    await h.ask(Q)
    st = (await h.http.get("/admin/stats", headers=ADMIN)).json()
    assert st["store"] == store_kind and st["entries"] == 1 and st["in_flight"] == 0
    assert st["breakers"] == {"primary": "closed"}
    import semcache
    assert st["version"] == semcache.__version__
    assert st["api_keys"] is None and st["embed_cache"] == {"entries": 1, "size": 10_000}
    assert st["settings"]["threshold"] == 0.95 and st["settings"]["guard"] == "numbers"
    assert "admin-secret" not in str(st)


async def fill(h):
    for model in ("qwen3-8b", "llama-3.1-8b"):
        for tenant in ("acme", "globex"):
            await h.ask(Q, model=model, headers={"x-tenant": tenant})
    assert await h.store.size() == 4


async def test_remove_one_models_answers(store_kind):
    h = Harness(store_kind, admin_token="admin-secret", partition="header:X-Tenant")
    await fill(h)
    r = await h.http.delete("/admin/cache", params={"model": "qwen3-8b"}, headers=ADMIN)
    assert r.json() == {"removed": 2}
    assert (await h.ask(Q, model="qwen3-8b", headers={"x-tenant": "acme"})).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, model="llama-3.1-8b", headers={"x-tenant": "acme"})).headers["x-semcache"] == "exact"


async def test_remove_one_tenants_answers_including_from_semantic_search(store_kind):
    h = Harness(store_kind, admin_token="admin-secret", partition="header:X-Tenant")
    h.embedder.set(Q, 0.0)
    h.embedder.set("What's the return window?", 5.0)
    await fill(h)
    r = await h.http.delete("/admin/cache", params={"partition": "acme"}, headers=ADMIN)
    assert r.json() == {"removed": 2}
    if store_kind == "redis":                         # the vectors went too, not just the answers
        sets = [k async for k in h.store.r.scan_iter(match=f"{h.store.prefix}:v:*")]
        assert sum([await h.store.r.execute_command("VCARD", k) for k in sets]) == 2
    r = await h.ask("What's the return window?", model="qwen3-8b", headers={"x-tenant": "acme"})
    assert r.headers["x-semcache"] == "miss"
    r = await h.ask("What's the return window?", model="qwen3-8b", headers={"x-tenant": "globex"})
    assert r.headers["x-semcache"] == "semantic"


async def test_remove_everything_needs_all_true(store_kind):
    h = Harness(store_kind, admin_token="admin-secret", partition="header:X-Tenant")
    await fill(h)
    assert (await h.http.delete("/admin/cache", headers=ADMIN)).status_code == 400
    r = await h.http.delete("/admin/cache", params={"all": "true"}, headers=ADMIN)
    assert r.json() == {"removed": 4}
    assert await h.store.size() == 0
    if store_kind == "redis":
        assert [k async for k in h.store.r.scan_iter(match=f"{h.store.prefix}:*")] == []


async def test_delete_needs_the_token():
    h = Harness(admin_token="admin-secret")
    assert (await h.http.delete("/admin/cache", params={"all": "true"})).status_code == 401


def chat(question, **fields):
    return {"model": "m", "temperature": 0, "messages": [{"role": "system", "content": "You are a support bot."},
                                                         {"role": "user", "content": question}], **fields}


async def test_lookup_explains_a_near_miss_without_calling_the_model():
    h = Harness(admin_token="admin-secret")
    h.embedder.set(Q, 0.0)
    h.embedder.set("How long does shipping take?", 30.0)             # cosine 0.866
    await h.ask(Q)
    r = await h.http.post("/admin/lookup", json=chat("How long does shipping take?"), headers=ADMIN)
    got = r.json()
    assert got["result"] == "miss" and got["threshold"] == 0.95
    assert got["closest"]["question"] == Q and got["closest"]["similarity"] == 0.866
    assert h.primary.calls == 1
    assert h.metric("semcache_requests_total", result="miss") == 1    # the dry run is not counted


async def test_lookup_refuses_a_body_the_chat_endpoint_refuses():
    # Half a surrogate pair and very deep nesting were a 500 here, and NaN or 1e999 a "miss", though a chat request
    # with any of them is a 400 and never reaches the cache.
    h = Harness(admin_token="admin-secret")
    asked = b'{"model":"m","temperature":%s,"messages":[{"role":"user","content":"%s"}]}'
    for raw in (asked % (b"0", b"\\ud800"), asked % (b"NaN", b"hi"), asked % (b'0,"top_p":1e999', b"hi"),
                b"[" * 100_000):
        r = await h.http.post("/admin/lookup", content=raw, headers=ADMIN)
        assert r.status_code == 400, raw[:80]
        assert (await h.http.post("/v1/chat/completions", content=raw)).status_code == 400, raw[:80]


async def test_lookup_shows_hits_and_guard_refusals():
    h = Harness(admin_token="admin-secret", guard="numbers")
    h.embedder.set("Tax brackets for 2024", 0.0)
    h.embedder.set("Tax brackets for 2025", 2.0)
    await h.ask("Tax brackets for 2024")
    exact = (await h.http.post("/admin/lookup", json=chat("tax brackets for 2024"), headers=ADMIN)).json()
    assert exact["result"] == "exact" and exact["closest"]["similarity"] == 1.0
    guarded = (await h.http.post("/admin/lookup", json=chat("Tax brackets for 2025"), headers=ADMIN)).json()
    assert guarded["result"] == "miss" and guarded["refused_by"] == "numbers"
    bypass = (await h.http.post("/admin/lookup", json=chat("x", temperature=0.9), headers=ADMIN)).json()
    assert bypass == {"result": "bypass", "threshold": 0.95, "reason": "temperature"}


async def test_lookup_in_a_tenants_partition():
    h = Harness(admin_token="admin-secret", partition="header:X-Tenant")
    await h.ask(Q, headers={"x-tenant": "acme"})
    def look(p):
        return h.http.post("/admin/lookup", json=chat(Q), params={"partition": p} if p else None, headers=ADMIN)
    assert (await look("acme")).json()["result"] == "exact"
    assert (await look("globex")).json()["result"] == "miss"
    assert (await look("")).json()["reason"] == "no-partition"


async def test_lookup_with_answers_kept_by_caller_asks_for_the_caller(tmp_path):
    # Without ?partition= it said "miss" to a question the cache held an answer for: it looked among the answers of
    # no caller, and a chat request without one is a 401.
    key = "sk-" + "a" * 8
    keys = tmp_path / "keys"
    keys.write_text(f"shop-a:{key}\n")
    h = Harness(admin_token="admin-secret", partition="caller", api_keys_file=str(keys))
    await h.ask(Q, headers={"authorization": f"Bearer {key}"})
    for params in (None, {"partition": ""}):
        r = await h.http.post("/admin/lookup", json=chat(Q), params=params, headers=ADMIN)
        assert r.status_code == 400 and "partition=" in r.json()["error"]["message"], r.text
    r = await h.http.post("/admin/lookup", json=chat(Q), params={"partition": "shop-a"}, headers=ADMIN)
    assert r.json()["result"] == "exact"


def test_readme_admin_table_matches_the_routes():
    import re
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    section = readme.split("## Admin API", 1)[1].split("\n## ", 1)[0]
    documented = {(m, p) for m, p in re.findall(r"\| `(GET|POST|DELETE) (/admin/[a-z]+)", section)}
    app = Harness(admin_token="t").app
    routes = {(m, r.path) for r in app.routes if r.path.startswith("/admin") for m in r.methods}
    assert documented == routes


async def test_export_writes_every_answer_with_its_vector(store_kind):
    import base64
    import json

    import numpy as np
    h = Harness(store_kind, admin_token="admin-secret", partition="header:X-Tenant")
    h.embedder.set(Q, 0.0)
    await h.ask(Q, headers={"x-tenant": "acme"})
    await h.ask("Where is my order?", headers={"x-tenant": "globex"}, model="qwen3-8b")
    r = await h.http.get("/admin/export", headers=ADMIN)
    assert r.headers["content-type"].startswith("application/x-ndjson")
    rows = sorted((json.loads(line) for line in r.text.splitlines()), key=lambda x: x["question"])
    assert [(x["question"], x["partition"], x["model"]) for x in rows] == [
        (Q, "acme", "m"), ("Where is my order?", "globex", "qwen3-8b")]
    vec = np.frombuffer(base64.b64decode(rows[0]["vector"]), dtype=np.float32)
    assert vec.shape == (64,) and abs(vec[0] - 1.0) < 1e-6
    assert rows[0]["response"]["choices"][0]["message"]["content"] == "It is 30 days."
    assert (await h.http.get("/admin/export")).status_code == 401


async def test_an_export_from_redis_does_not_leave_out_a_vector_it_could_not_read():
    # Any error at all was taken for a question without a vector. One read past SEMCACHE_REDIS_TIMEOUT and the answer
    # was in the file without it: after the import it was never found by meaning again, and nothing said so.
    import json

    import pytest

    from semcache.store import RedisStore
    doc = json.dumps({"scope": "s", "question": "q", "response": {}, "created": 1000.0, "model": "m",
                      "partition": ""}).encode()

    class Redis:
        """One answer; `vemb` is what the read of its vector gives."""

        def __init__(self, vemb):
            self.vemb = vemb

        async def scan_iter(self, match, count):
            yield b"p:e:a"

        async def mget(self, keys):
            return [doc]

        async def execute_command(self, *args):
            if isinstance(self.vemb, Exception):
                raise self.vemb
            return self.vemb

    async def vectors(vemb):
        store = RedisStore(Redis(vemb), ttl=3600, prefix="p", clock=lambda: 1000.0)
        return [None if vec is None else vec.tolist() async for _, _, vec in store.items()]

    assert await vectors([b"1", b"0"]) == [[1.0, 0.0]]
    assert await vectors(None) == [None]                                # a long question: it never had one
    assert await vectors(Exception("ERR key does not exist")) == [None]
    with pytest.raises(TimeoutError):
        await vectors(TimeoutError("Timeout reading from redis:6379"))


async def test_export_then_import_carries_answers_to_another_store(store_kind):
    src = Harness("memory", admin_token="admin-secret")
    src.embedder.set(Q, 0.0)
    src.embedder.set("What's the return window?", 10.0)
    await src.ask(Q)
    await src.ask("Tell me about returns. " * 200)                  # long: stored without a vector
    dump = (await src.http.get("/admin/export", headers=ADMIN)).content
    dst = Harness(store_kind, admin_token="admin-secret")
    dst.store.clock = src.store.clock                                # the same wall clock, as in production
    dst.embedder.set("What's the return window?", 10.0)
    r = await dst.http.post("/admin/import", content=dump + b"\nnot json\n", headers=ADMIN)
    assert r.json() == {"imported": 2, "expired": 0, "older": 0, "bad": 1}
    assert (await dst.ask(Q)).headers["x-semcache"] == "exact"
    assert (await dst.ask("What's the return window?")).headers["x-semcache"] == "semantic"
    assert (await dst.ask("Tell me about returns. " * 200)).headers["x-semcache"] == "exact"
    assert dst.primary.calls == 0


async def test_import_keeps_each_answers_age(store_kind):
    import json
    h = Harness(store_kind, admin_token="admin-secret", ttl_seconds=3600)
    h.store.clock = h.clock
    row = {"exact": "x" * 64, "space": "s", "question": "q", "response": {"choices": []}, "model": "m",
           "partition": "", "vector": None}
    lines = [json.dumps({**row, "exact": "a" * 64, "created": h.clock.t - 3000}),
             json.dumps({**row, "exact": "b" * 64, "created": h.clock.t - 4000})]
    r = await h.http.post("/admin/import", content="\n".join(lines).encode(), headers=ADMIN)
    assert r.json() == {"imported": 1, "expired": 1, "older": 0, "bad": 0}
    if store_kind == "redis":
        assert 590 <= await h.store.r.ttl(h.store._ek("a" * 64)) <= 600
    else:
        h.clock.t += 601
        assert await h.store.get("a" * 64) is None


async def test_stats_count_the_client_keys_in_force(tmp_path):
    keys = tmp_path / "keys"
    keys.write_text("a:sk-1\nb:sk-2\nc:sk-3\n")
    h = Harness(admin_token="admin-secret", api_keys_file=str(keys))
    assert (await h.http.get("/admin/stats", headers=ADMIN)).json()["api_keys"] == 3


async def test_import_skips_vectors_it_cannot_search_and_carries_on(store_kind):
    import base64
    import json

    import numpy as np
    h = Harness(store_kind, admin_token="admin-secret")
    h.store.clock = h.clock

    def line(exact, vec, question="q"):
        b64 = base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode()
        return json.dumps({"exact": exact * 64, "space": "s", "question": question, "created": h.clock.t,
                           "response": {"choices": []}, "vector": b64})

    lines = [line("a", [3.0, 0.0, 0.0, 0.0]),            # not unit length: stored as unit length
             line("b", [1.0, 0.0, 0.0]),                 # another length than the scope's: was a 500 here
             line("c", [0.0, 0.0, 0.0, 0.0]),            # zero
             line("d", [float("nan"), 0.0, 0.0, 0.0]),   # not finite
             line("e", [0.0, 1.0, 0.0, 0.0], "q2")]      # after the bad ones, still imported
    r = await h.http.post("/admin/import", content="\n".join(lines).encode(), headers=ADMIN)
    assert r.json() == {"imported": 2, "expired": 0, "older": 0, "bad": 3}
    found, sim = await h.store.search("s", np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert found.question == "q" and abs(sim - 1.0) < 1e-6


async def test_import_refuses_a_time_that_is_not_finite_and_caps_one_in_the_future(store_kind):
    """json.loads takes NaN and Infinity: an Infinity created time was a 500 halfway through a Redis import
    (int(inf)), and NaN was stored as an answer that is never live. A time ahead of this pod's clock (another
    pod's clock, skewed) kept the answer past the TTL and showed a negative age."""
    import json
    h = Harness(store_kind, admin_token="admin-secret", ttl_seconds=3600)
    h.store.clock = h.clock
    row = {"space": "s", "question": "q", "response": {"choices": []}, "model": "m", "partition": "", "vector": None}
    lines = [json.dumps({**row, "exact": "a" * 64}) [:-1] + ', "created": Infinity}',
             json.dumps({**row, "exact": "b" * 64})[:-1] + ', "created": NaN}',
             json.dumps({**row, "exact": "c" * 64, "created": h.clock.t + 86400}),
             json.dumps({**row, "exact": "d" * 64, "created": h.clock.t})]
    r = await h.http.post("/admin/import", content="\n".join(lines).encode(), headers=ADMIN)
    assert r.json() == {"imported": 2, "expired": 0, "older": 0, "bad": 2}
    assert (await h.store.get("c" * 64)).created == h.clock.t
    if store_kind == "redis":
        assert await h.store.r.ttl(h.store._ek("c" * 64)) <= 3600
    else:
        h.clock.t += 3601
        assert await h.store.get("c" * 64) is None


async def test_import_refuses_fields_of_the_wrong_type():
    """A question that is not text was stored, and the first request it was a semantic hit for went through the
    guard with it: a 500 for a user, long after the import. A partition or model that is not text could never be
    removed by ?partition= or ?model=, which compare text."""
    import json
    h = Harness(admin_token="admin-secret", guard="numbers")
    h.store.clock = h.clock
    src = Harness(admin_token="admin-secret")
    src.embedder.set(Q, 0.0)
    await src.ask(Q)
    good = json.loads((await src.http.get("/admin/export", headers=ADMIN)).text.splitlines()[0])
    good["created"] = h.clock.t
    lines = [json.dumps({**good, "question": 123}), json.dumps({**good, "partition": 7}),
             json.dumps({**good, "model": ["m"]}), json.dumps({**good, "exact": None}),
             json.dumps({**good, "space": {}})]
    r = await h.http.post("/admin/import", content="\n".join(lines).encode(), headers=ADMIN)
    assert r.json() == {"imported": 0, "expired": 0, "older": 0, "bad": 5}
    h.embedder.set("What is the return window for 2 items?", 5.0)
    assert (await h.ask("What is the return window for 2 items?")).status_code == 200


def import_row(created, **changes):
    return {"exact": "a" * 64, "space": "s", "question": "q", "response": {"choices": []}, "created": created,
            "model": "m", "partition": "", "vector": None, **changes}


async def test_import_counts_a_line_that_is_not_an_answer_at_all_and_carries_on():
    """A line that is JSON but not an object (a stray number, a list), one nested too deep to read and a created
    time too large for a float each stopped the import with a 500, with the answers after it not loaded."""
    import json
    for line in ("123", "[1]", "null", '"x"', "[" * 200_000, json.dumps(import_row(10**400))):
        h = Harness(admin_token="admin-secret")
        h.store.clock = h.clock
        content = line + "\n" + json.dumps(import_row(h.clock.t))
        r = await h.http.post("/admin/import", content=content.encode(), headers=ADMIN)
        assert r.status_code == 200, line[:20]
        assert r.json() == {"imported": 1, "expired": 0, "older": 0, "bad": 1}, line[:20]


async def test_import_refuses_an_answer_that_could_not_be_served():
    """The response was only checked to be an object. One whose usage, choices or message had the wrong type, or
    that held a number JSON has no form for, was imported and then broke every request it was a hit for."""
    import json

    from tests.conftest import completion
    src = Harness(admin_token="admin-secret")
    await src.ask(Q)
    good = json.loads((await src.http.get("/admin/export", headers=ADMIN)).text)
    message = {"role": "assistant", "content": "x"}
    for response in ({**completion(), "usage": 5}, {**completion(), "usage": {"completion_tokens": "many"}},
                     {**completion(), "usage": {"completion_tokens": -1}}, {**completion(), "choices": None},
                     {**completion(), "choices": ["text"]}, {"choices": [{"message": "text"}]},
                     {"choices": [{"message": {**message, "content": 5}}]},
                     {**completion(), "score": float("nan")}, {**completion(), "id": "\ud800"}):
        h = Harness(admin_token="admin-secret")
        r = await h.http.post("/admin/import", content=json.dumps({**good, "response": response}), headers=ADMIN)
        assert r.json() == {"imported": 0, "expired": 0, "older": 0, "bad": 1}, response
        for stream in (False, True):
            assert (await h.ask(Q, stream=stream)).status_code == 200


async def test_an_empty_partition_or_model_does_not_remove_every_answer():
    # ?partition=$TENANT with TENANT unset. Without partitioning every answer's partition is "", so the call matched,
    # and removed, all of them, which is what all=true is there to ask for.
    h = Harness(admin_token="admin-secret")
    await h.ask(Q)
    await h.ask("Where is my order?")
    for params in ({"partition": ""}, {"model": ""}, {"model": "m", "partition": ""}):
        r = await h.http.delete("/admin/cache", params=params, headers=ADMIN)
        assert r.status_code == 400 and "empty" in r.json()["error"]["message"], params
    assert await h.store.size() == 2


class StoreDown:
    """A store every call of which fails, as RedisStore's do with Redis unreachable."""

    @staticmethod
    def clock():
        return 1000.0

    def __getattr__(self, name):
        async def fail(*args, **kwargs):
            raise ConnectionError("Error 111 connecting to redis:6379")
        return fail


async def test_with_the_store_down_the_admin_api_says_so():
    import json

    from tests.test_proxy import with_store
    h = with_store(StoreDown(), admin_token="admin-secret")
    for method, path, content in (("GET", "/admin/stats", None), ("DELETE", "/admin/cache?all=true", None),
                                  ("GET", "/admin/export", None),
                                  ("POST", "/admin/import", json.dumps(import_row(1000.0)).encode())):
        r = await h.http.request(method, path, content=content, headers=ADMIN)
        assert r.status_code == 503, path
        assert r.json()["error"] == {"message": "the store failed: ConnectionError: Error 111 connecting to "
                                                "redis:6379", "type": "store_unavailable"}


async def test_a_delete_redis_refuses_is_not_reported_as_removed():
    """The answers were removed in a pipeline whose errors were dropped, and every answer that matched was counted.
    On a Redis that refuses the command (a replica after a failover, a user without the right) nothing was removed,
    and an operator erasing a tenant's data was told all of it was."""
    import json

    from semcache.store import RedisStore
    from tests.test_proxy import with_store
    docs = {f"p:e:{k}": json.dumps({"scope": "s", "question": "q", "response": {}, "created": 1.0, "model": "m",
                                    "partition": "acme"}).encode() for k in ("a", "b")}

    class Pipeline:
        def __init__(self, unlink):
            self.unlink_reply, self.replies = unlink, []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        def unlink(self, key):
            self.replies.append(self.unlink_reply)

        def execute_command(self, *args):
            self.replies.append(0)

        async def execute(self, raise_on_error=True):
            return self.replies

    class Redis:
        """What a delete by partition uses of a client; `unlink` is Redis's reply to each UNLINK."""

        def __init__(self, unlink):
            self.unlink = unlink

        async def scan_iter(self, match, count):
            for k in docs:
                yield k.encode()

        async def mget(self, keys):
            return list(docs.values())

        def pipeline(self, transaction):
            return Pipeline(self.unlink)

    readonly = Exception("READONLY You can't write against a read only replica.")
    for reply, status, removed in ((1, 200, 2), (0, 200, 0), (readonly, 503, None)):   # 0: it expired just before
        h = with_store(RedisStore(Redis(reply), ttl=60, prefix="p"), admin_token="admin-secret")
        r = await h.http.delete("/admin/cache", params={"partition": "acme"}, headers=ADMIN)
        assert r.status_code == status and r.json().get("removed") == removed, r.text
    assert "READONLY" in r.json()["error"]["message"]


async def test_an_imported_answer_goes_by_its_age_not_by_when_it_arrived():
    """The memory store evicted, expired and exported in the order answers arrived. An export from Redis is in no
    order, and a pod answers requests before its import runs: past SEMCACHE_MAX_ENTRIES the newest answers went
    first, and an answer that had expired behind a live one was kept."""
    import json
    h = Harness(admin_token="admin-secret", ttl_seconds=3600, max_entries=3)
    h.store.clock = h.clock
    async def load(name, age):
        row = import_row(h.clock.t - age, exact=name, question=name)
        r = await h.http.post("/admin/import", content=json.dumps(row).encode(), headers=ADMIN)
        assert r.json()["imported"] == 1

    async def held():
        text = (await h.http.get("/admin/export", headers=ADMIN)).text
        return [json.loads(line)["question"] for line in text.splitlines()]

    await load("new", 0)
    await load("oldest", 3000)
    await load("old", 2000)
    assert await held() == ["oldest", "old", "new"]
    await load("newer", 0)                                  # one too many: the oldest goes, not the first to arrive
    assert await held() == ["old", "new", "newer"]
    h.clock.t += 1700                                       # "old" is past its hour, the others are not
    assert await h.store.size() == 2 and set(h.store.entries) == {"new", "newer"}
    for _ in range(500):                                    # replacing an answer does not pile up its old ages
        await load("new", 0)
    assert await held() == ["newer", "new"] and len(h.store.ages) < 100


async def test_an_import_does_not_replace_a_fresher_answer(store_kind):
    # A pod answers requests before its import runs: the old pod's answer to the same question took the place of the
    # one the model had just given, and was served until it expired.
    import json
    h = Harness(store_kind, admin_token="admin-secret", ttl_seconds=3600)
    h.store.clock = h.clock
    await h.ask(Q)
    fresh = json.loads((await h.http.get("/admin/export", headers=ADMIN)).text)
    old = {**fresh["response"], "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": "the old answer"}}]}

    async def load(age):
        row = {**fresh, "response": old, "created": h.clock.t - age}
        return (await h.http.post("/admin/import", content=json.dumps(row).encode(), headers=ADMIN)).json()

    async def served():
        return (await h.ask(Q)).json()["choices"][0]["message"]["content"]

    assert await load(600) == {"imported": 0, "expired": 0, "older": 1, "bad": 0}
    assert await served() == "It is 30 days."
    h.clock.t += 60                                         # and one written since is taken, as before
    assert await load(30) == {"imported": 1, "expired": 0, "older": 0, "bad": 0}
    assert await served() == "the old answer"


async def test_an_import_does_not_replace_an_answer_stored_while_it_looked():
    # On Redis the import read what was held and wrote in two steps. The model's answer to the same question, stored by
    # another request in between, was replaced by the file's older one.
    import json

    from semcache.store import RedisStore
    from tests.test_proxy import with_store

    def doc(created, content):
        return json.dumps({"scope": "s", "question": "q", "response": {"content": content}, "created": created,
                           "model": "m", "partition": ""})

    class Pipeline:
        """Commands are queued, except a GET between WATCH and MULTI."""

        def __init__(self, redis):
            self.redis, self.queued = redis, []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def get(self, key):
            return await self.redis.get(key)

        def multi(self):
            pass

        def set(self, key, value, ex):
            self.queued.append((key, value))

        async def execute(self):
            self.redis.held.update(self.queued)

    class Redis:
        """One more answer is stored right after the first read, as another request on another replica would."""

        def __init__(self, arrives):
            self.held, self.arrives, self.reads = {}, arrives, 0

        async def get(self, key):
            value, self.reads = self.held.get(key), self.reads + 1
            if self.reads == 1:
                self.held[key] = self.arrives
            return value

        def pipeline(self, transaction):
            return Pipeline(self)

        async def transaction(self, func, *watches, value_from_callable):
            """As redis-py's: what func queues is written only if no watched key changed since, else func runs again."""
            while True:
                before, p = [self.held.get(k) for k in watches], Pipeline(self)
                value = await func(p)
                if before == [self.held.get(k) for k in watches]:
                    await p.execute()
                    return value

    for age_of_the_other, outcome, served in ((0, "older", "the model's"), (900, "imported", "the file's")):
        r = Redis(doc(1000.0 - age_of_the_other, "the model's"))
        h = with_store(RedisStore(r, ttl=3600, prefix="p", clock=lambda: 1000.0), admin_token="admin-secret")
        row = import_row(400.0, response={"choices": [], "content": "the file's"})
        counts = (await h.http.post("/admin/import", content=json.dumps(row).encode(), headers=ADMIN)).json()
        assert counts == {"imported": 0, "expired": 0, "older": 0, "bad": 0, outcome: 1}
        assert json.loads(r.held["p:e:" + "a" * 64])["response"]["content"] == served


async def test_a_tenant_whose_name_is_not_ascii_is_found_by_its_name():
    # The server hands a header over as Latin-1, so a tenant a gateway named "Zürich" in UTF-8 was kept as "ZÃ¼rich":
    # removing its answers by name removed none, and said so with a 200.
    h = Harness(partition="header:X-Tenant", admin_token="tok")
    admin = {"authorization": "Bearer tok"}
    ask = {"model": "m", "temperature": 0, "messages": [{"role": "system", "content": "You are a support bot."},
                                                        {"role": "user", "content": "q"}]}
    for tenant in ("Z\u00fcrich", "\u6771\u4eac", "acme"):
        await h.ask("q", headers={"x-tenant": tenant.encode()})
        r = await h.http.post("/admin/lookup", params={"partition": tenant}, json=ask, headers=admin)
        assert r.json()["result"] == "exact", tenant
        r = await h.http.delete("/admin/cache", params={"partition": tenant}, headers=admin)
        assert r.json() == {"removed": 1}, tenant
    await h.ask("q", headers={"x-tenant": "Z\u00fcrich".encode("latin-1")})     # sent as Latin-1, read as before
    assert [e.partition for e in h.store.entries.values()] == ["Z\u00fcrich"]


async def test_two_tenants_whose_names_end_in_an_accented_letter_do_not_share_answers():
    # In UTF-8 "à" ends in the byte A0 and "Å" in 85. Read as Latin-1 both are spaces, and were stripped: "Voilà" and
    # "VoilÅ" were one tenant.
    h = Harness(partition="header:X-Tenant")
    await h.ask("q", headers={"x-tenant": "Voil\u00e0".encode()})
    assert (await h.ask("q", headers={"x-tenant": "Voil\u00c5".encode()})).headers["x-semcache"] == "miss"
