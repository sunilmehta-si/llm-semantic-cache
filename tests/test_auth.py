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
