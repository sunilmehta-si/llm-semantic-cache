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
