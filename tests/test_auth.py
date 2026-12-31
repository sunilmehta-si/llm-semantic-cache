import pytest

from semcache.auth import ApiKeys, KeyFileError, parse_keys
from tests.conftest import Harness

Q = "How long do I have to return an item?"


def keyfile(tmp_path, text="# tenants\nshop-a:sk-aaa\n\nshop-b : sk-bbb\n"):
    p = tmp_path / "keys"
    p.write_text(text)
    return str(p)


def test_the_key_file_maps_keys_to_names(tmp_path):
    k = ApiKeys(keyfile(tmp_path))
    assert k.caller("Bearer sk-aaa") == "shop-a"
    assert k.caller("bearer sk-bbb") == "shop-b"
    for bad in (None, "", "Bearer", "Bearer ", "Basic sk-aaa", "Bearer sk-ccc", "sk-aaa"):
        assert k.caller(bad) is None


def test_only_digests_of_the_keys_are_held(tmp_path):
    k = ApiKeys(keyfile(tmp_path))
    assert all(isinstance(d, bytes) and len(d) == 32 for d in k.keys)
    assert "sk-aaa" not in repr(k.keys)


@pytest.mark.parametrize("text,message", [
    ("shop-a sk-aaa\n", "line 1: expected name:key"),
    (":sk-aaa\n", "line 1: expected name:key"),
    ("shop-a:\n", "line 1: expected name:key"),
    ("a:sk-1\nb:sk-1\n", "line 2: the key for 'b' is already used by 'a'"),
    ("# nothing\n", "holds no keys"),
    # curl sends UTF-8 and the server reads Latin-1: the file was fine, and the client got 401 for the right key
    ("a:sk-1\nb:cl" + "\u00e9" + "\n", "line 2: the key for 'b' must be printable ASCII"),
    ("a:sk" + "\u200b" + "-1\n", "line 1: the key for 'a' must be printable ASCII"),    # pasted from a web page
])
def test_a_bad_key_file_stops_start_up(text, message):
    with pytest.raises(KeyFileError, match=message):
        parse_keys(text)


async def test_without_a_key_the_cache_is_not_even_looked_at(tmp_path):
    h = Harness(api_keys_file=keyfile(tmp_path))
    await h.ask(Q, headers={"authorization": "Bearer sk-aaa"})
    for headers in ({}, {"authorization": "Bearer sk-wrong"}):
        r = await h.ask(Q, headers=headers)
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "invalid_api_key"
        assert r.headers["www-authenticate"] == "Bearer"
        assert "x-semcache" not in r.headers
    assert h.primary.calls == 1 and h.embedder.calls == 1
    assert h.metric("semcache_rejected_total", reason="unauthorized") == 2


async def test_with_a_key_requests_are_answered_and_health_stays_open(tmp_path):
    h = Harness(api_keys_file=keyfile(tmp_path))
    r = await h.ask(Q, headers={"authorization": "Bearer sk-bbb"})
    assert r.status_code == 200
    for path in ("/healthz", "/readyz", "/metrics"):
        assert (await h.http.get(path)).status_code == 200


def test_readme_key_file_example_parses():
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    example = readme.split("`name:key` lines:\n\n```\n", 1)[1].split("```", 1)[0]
    assert sorted(parse_keys(example).values()) == ["shop-a", "shop-b"]


async def test_a_partition_header_is_taken_as_given_and_the_readme_says_so():
    # A client can name another tenant in the header, and gets its answers. The README claimed without condition
    # that a tenant's answer is never another tenant's hit; it now says the header must come from a gateway.
    from pathlib import Path
    h = Harness(partition="header:X-Tenant")
    await h.ask(Q, headers={"x-tenant": "acme"})
    assert (await h.ask(Q, headers={"x-tenant": "acme"})).headers["x-semcache"] == "exact"   # anyone may claim acme
    readme = " ".join((Path(__file__).resolve().parents[1] / "README.md").read_text().split())
    assert "that holds only if the header cannot be chosen by the client" in readme
    assert "a gateway that sets the header from its own authentication and overwrites what the client sent" in readme


async def test_partitioned_by_caller_one_tenant_never_gets_anothers_answer(tmp_path, store_kind):
    h = Harness(store_kind, api_keys_file=keyfile(tmp_path), partition="caller")
    a, b = {"authorization": "Bearer sk-aaa"}, {"authorization": "Bearer sk-bbb"}
    h.embedder.set(Q, 0.0)
    h.embedder.set("What's the return window?", 5.0)
    await h.ask(Q, headers=a)
    assert (await h.ask(Q, headers=b)).headers["x-semcache"] == "miss"
    assert (await h.ask("What's the return window?", headers=b)).headers["x-semcache"] == "semantic"
    assert (await h.ask(Q, headers=a)).headers["x-semcache"] == "exact"
    assert h.primary.calls == 2


async def test_partitioned_by_header(store_kind):
    h = Harness(store_kind, partition="header:X-Tenant")
    await h.ask(Q, headers={"x-tenant": "acme"})
    assert (await h.ask(Q, headers={"x-tenant": "globex"})).headers["x-semcache"] == "miss"
    assert (await h.ask(Q, headers={"x-tenant": "acme"})).headers["x-semcache"] == "exact"


def test_a_partition_header_may_have_any_name_a_header_can():
    from semcache.config import Settings
    for name in ("X-Tenant", " x-tenant ", "x_tenant", "Tenant.Id", "X-Tenant-2"):
        assert Settings.from_env({"SEMCACHE_PARTITION": f"header:{name}"}).partition == f"header:{name}".strip()


async def test_without_the_partition_header_nothing_is_cached():
    h = Harness(partition="header:X-Tenant")
    for _ in range(2):
        r = await h.ask(Q)
        assert r.headers["x-semcache-bypass"] == "no-partition"
    assert h.primary.calls == 2 and await h.store.size() == 0


@pytest.mark.parametrize("value,message", [
    ("tenant", "SEMCACHE_PARTITION must be empty, caller or header:NAME"),
    ("header:", "SEMCACHE_PARTITION must be empty, caller or header:NAME"),
    ("caller", "needs SEMCACHE_API_KEYS_FILE"),
    ("header:Authorization", "must not be the authorization header"),   # would store every client's key
    ("header: x-api-key", "must not be the x-api-key header"),
    ("header:Cookie", "must not be the cookie header"),
    # names no request can carry: every request went uncached, as one that names no tenant
    ("header:X Tenant", "SEMCACHE_PARTITION names 'x tenant', which cannot be a header's name"),
    ("header:X-Tenant,X-Org", "cannot be a header's name"),
    ("header:X-Tenant:", "cannot be a header's name"),
    ("header:Mandant-Köln", "cannot be a header's name"),
])
def test_bad_partition_settings(value, message):
    from semcache.config import Settings
    with pytest.raises(ValueError, match=message):
        Settings.from_env({"SEMCACHE_PARTITION": value})


def test_a_rotated_key_file_takes_effect_without_a_restart(tmp_path):
    from tests.conftest import Clock
    path, clock, outcomes = keyfile(tmp_path), Clock(), []
    k = ApiKeys(path, recheck=10, clock=clock, on_reload=outcomes.append)
    (tmp_path / "keys").write_text("shop-a:sk-new\n")
    assert k.caller("Bearer sk-aaa") == "shop-a"        # not looked at again within 10 s
    clock.t += 10
    assert k.caller("Bearer sk-aaa") is None
    assert k.caller("Bearer sk-new") == "shop-a"
    assert outcomes == ["ok"]


def test_a_broken_key_file_keeps_the_keys_already_loaded(tmp_path):
    from tests.conftest import Clock
    path, clock, outcomes = keyfile(tmp_path), Clock(), []
    k = ApiKeys(path, recheck=10, clock=clock, on_reload=outcomes.append)
    (tmp_path / "keys").write_text("half-written")
    clock.t += 10
    assert k.caller("Bearer sk-aaa") == "shop-a"
    (tmp_path / "keys").unlink()
    clock.t += 10
    assert k.caller("Bearer sk-bbb") == "shop-b"
    assert outcomes == ["error", "error"]


async def test_a_key_file_that_is_not_utf8_keeps_the_keys_and_the_requests(tmp_path):
    # PowerShell's `>` writes UTF-16. Decoding it raised an error nothing caught: a request got a 500, once every
    # recheck, and semcache config a traceback.
    import io

    from semcache.__main__ import show_config
    from tests.conftest import Clock
    path, clock, outcomes = keyfile(tmp_path), Clock(), []
    k = ApiKeys(path, recheck=10, clock=clock, on_reload=outcomes.append)
    (tmp_path / "keys").write_bytes("shop-a:sk-new\n".encode("utf-16"))
    clock.t += 10
    assert k.caller("Bearer sk-aaa") == "shop-a"
    assert outcomes == ["error"]
    with pytest.raises(KeyFileError, match="is not UTF-8 text"):
        ApiKeys(path)
    out = io.StringIO()
    assert show_config({"SEMCACHE_API_KEYS_FILE": path}, out) == 1 and "is not UTF-8 text" in out.getvalue()


def test_a_byte_order_mark_is_not_part_of_the_first_name(tmp_path):
    # Windows editors put one in front of the file. The first caller's name, and with it its partition, became
    # "\ufeffshop-a": /admin/cache?partition=shop-a removed nothing.
    (tmp_path / "keys").write_bytes("shop-a:sk-aaa\n".encode("utf-8-sig"))
    assert ApiKeys(str(tmp_path / "keys")).caller("Bearer sk-aaa") == "shop-a"
