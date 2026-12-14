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
