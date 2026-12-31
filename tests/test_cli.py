import io
import json

from semcache.__main__ import SECRETS, show_config


def run(env):
    out = io.StringIO()
    code = show_config(env, out)
    return code, out.getvalue()


def test_config_prints_the_settings_in_force_and_hides_secrets():
    code, out = run({"SEMCACHE_THRESHOLD": "0.9", "SEMCACHE_UPSTREAM_API_KEY": "sk-live-123",
                     "SEMCACHE_ADMIN_TOKEN": "tok"})
    assert code == 0
    shown = json.loads(out)
    assert shown["threshold"] == 0.9 and shown["store"] == "memory"
    assert shown["upstream_api_key"] == "(set)" and shown["admin_token"] == "(set)" and shown["embed_api_key"] == ""
    assert "sk-live-123" not in out and '"tok"' not in out


def test_config_fails_on_a_bad_setting():
    code, out = run({"SEMCACHE_TTL_SECONDS": "0"})
    assert code == 1 and out.startswith("error: SEMCACHE_TTL_SECONDS must be above 0")


def test_a_number_setting_must_be_finite():
    # float() takes nan and inf. SEMCACHE_MAX_TEMPERATURE=nan made every temperature compare as not too hot, so
    # sampled answers were cached; a nan timeout or breaker reset passed the "above 0" check too.
    import pytest

    from semcache.config import Settings
    for name in ("SEMCACHE_MAX_TEMPERATURE", "SEMCACHE_UPSTREAM_TIMEOUT", "SEMCACHE_BREAKER_RESET_SECONDS",
                 "SEMCACHE_REDIS_TIMEOUT"):
        for raw in ("nan", "inf", "-Infinity"):
            with pytest.raises(ValueError, match=f"{name} must be a number"):
                Settings.from_env({name: raw})


def test_config_hides_a_password_written_into_a_url():
    # redis-py reads the password from the URL (redis://:PASSWORD@host or redis://user:PASSWORD@host), and that is
    # how many set it; the URL itself was printed as is.
    from semcache.config import Settings
    code, out = run({"SEMCACHE_REDIS_URL": "redis://default:hunter2-secret@redis:6379/0",
                     "SEMCACHE_UPSTREAM_URL": "https://bob:pa55@gateway.example/openai"})
    assert code == 0 and "hunter2-secret" not in out and "pa55" not in out
    shown = json.loads(out)
    assert shown["redis_url"] == "redis://default:(set)@redis:6379/0"
    assert shown["upstream_url"] == "https://bob:(set)@gateway.example/openai"
    assert "hunter2-secret" not in repr(Settings.from_env({"SEMCACHE_REDIS_URL": "redis://:hunter2-secret@r:6379"}))


def test_config_checks_the_keys_file(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.write_text("a:sk-1\nb:sk-2\n")
    bad.write_text("a sk-1\n")
    code, out = run({"SEMCACHE_API_KEYS_FILE": str(good)})
    assert code == 0 and f"api keys: 2 in {good}" in out and "sk-1" not in out
    code, out = run({"SEMCACHE_API_KEYS_FILE": str(bad)})
    assert code == 1 and "line 1: expected name:key" in out
    code, out = run({"SEMCACHE_API_KEYS_FILE": str(tmp_path / "missing")})
    assert code == 1


def test_config_warns_about_typos():
    code, out = run({"SEMCACHE_TRESHOLD": "0.9"})
    assert code == 0 and "warning: SEMCACHE_TRESHOLD is not a semcache setting" in out


def test_every_secret_setting_is_hidden():
    from dataclasses import fields

    from semcache.config import Settings
    hidden = {f.name for f in fields(Settings) if not f.repr}
    assert hidden == set(SECRETS)


def test_serve_passes_the_graceful_timeout_to_uvicorn(monkeypatch):
    import uvicorn

    from semcache.__main__ import main
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    main(["serve", "--port", "9000", "--graceful-timeout", "12"])
    assert seen["port"] == 9000 and seen["timeout_graceful_shutdown"] == 12.0
    main([])
    assert seen["port"] == 8080 and seen["timeout_graceful_shutdown"] == 25.0


def test_readme_configuration_lists_every_setting_with_its_default():
    import re
    from dataclasses import fields
    from pathlib import Path

    from semcache.config import Settings
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    section = readme.split("## Configuration", 1)[1].split("\n## ", 1)[0]
    rows = dict(re.findall(r"^\| `(SEMCACHE_[A-Z_]+)` \| ([^|]+) \|", section, re.M))
    want = {}
    for f in fields(Settings):
        v = f.default
        if not f.repr:
            shown = "(none)"
        elif isinstance(v, bool):
            shown = f"`{str(v).lower()}`"
        elif v == "":
            shown = "(empty)"
        else:
            shown = f"`{v}`"
        want["SEMCACHE_" + f.name.upper()] = shown
    assert {k: v.strip() for k, v in rows.items()} == want


def test_serve_stops_with_one_line_for_a_bad_setting_or_a_missing_keys_file(monkeypatch, capsys):
    import pytest
    import uvicorn

    from semcache.__main__ import main
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: pytest.fail("must not start"))
    for env, message in ((("SEMCACHE_TTL_SECONDS", "0"), "semcache: SEMCACHE_TTL_SECONDS must be above 0, got 0"),
                         (("SEMCACHE_API_KEYS_FILE", "/nonexistent/keys"),
                          "semcache: No such file or directory: /nonexistent/keys")):
        monkeypatch.setenv(*env)
        with pytest.raises(SystemExit) as stop:
            main(["serve"])
        assert stop.value.code == 2
        assert capsys.readouterr().err.strip() == message
        monkeypatch.delenv(env[0])


def test_serve_refuses_a_port_or_drain_time_it_cannot_use(monkeypatch, capsys):
    # --port 70000 reached the socket and ended in a traceback (OverflowError from bind); a negative
    # --graceful-timeout was taken and cut every request in flight off at SIGTERM.
    import pytest
    import uvicorn

    from semcache.__main__ import main
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: pytest.fail("must not start"))
    for args, message in ((["--port", "70000"], "--port: must be 1 to 65535, got 70000"),
                          (["--port", "0"], "--port: must be 1 to 65535, got 0"),
                          (["--graceful-timeout", "-1"], "--graceful-timeout: must be 0 or more, got -1"),
                          (["--graceful-timeout", "nan"], "--graceful-timeout: must be 0 or more, got nan")):
        with pytest.raises(SystemExit) as stop:
            main(["serve", *args])
        assert stop.value.code == 2
        assert message in capsys.readouterr().err


def test_one_version_everywhere(capsys):
    import re
    import tomllib
    from pathlib import Path

    import semcache
    from semcache.__main__ import main
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    assert semcache.__version__ == version
    main(["version"])
    assert capsys.readouterr().out.strip() == f"semcache {version}"
    manifest = (root / "deploy/semcache.yaml").read_text()
    image = re.search(r"image: ghcr.io/sunilmehta-si/llm-semantic-cache:(\S+)", manifest)
    assert image.group(1) == f"v{version}"                          # the tag the release workflow will push
    changelog = (root / "CHANGELOG.md").read_text()
    assert re.search(r"^## \[(\S+)\]", changelog, re.M).group(1) == version


async def test_a_newline_at_the_end_of_a_secret_is_not_part_of_it():
    # kubectl create secret --from-file, and echo | base64, keep the file's last newline. With it the admin token
    # matched no Authorization header (every call 401), and a model server's key made a header that cannot be sent:
    # every call failed until the breaker opened.
    from semcache.app import build_upstream
    from semcache.config import Settings
    from semcache.metrics import Metrics
    from tests.conftest import Harness
    s = Settings.from_env({"SEMCACHE_ADMIN_TOKEN": "tok\n", "SEMCACHE_UPSTREAM_API_KEY": "sk-1\r\n",
                           "SEMCACHE_REDIS_PASSWORD": " pass word \n", "SEMCACHE_API_KEYS_FILE": "\n"})
    r = await Harness(admin_token=s.admin_token).http.get("/admin/stats", headers={"authorization": "Bearer tok"})
    assert r.status_code == 200
    assert build_upstream(s, Metrics()).targets[0].client.headers["authorization"] == "Bearer sk-1"
    assert s.redis_password == " pass word "            # spaces can be part of a password; its line end cannot
    assert s.api_keys_file == ""


def test_a_url_that_cannot_be_called_stops_start_up_by_name():
    # semcache config said these were fine. http://vllm:80a then stopped `semcache serve` with a traceback, and the
    # others started a proxy whose every call failed.
    import pytest

    from semcache.config import Settings
    for name in ("SEMCACHE_UPSTREAM_URL", "SEMCACHE_FALLBACK_URL", "SEMCACHE_EMBED_URL"):
        for url in ("http://vllm:80a", "http://vllm:99999", "http://", "http://:8000", "http://[::1", "vllm:8000"):
            with pytest.raises(ValueError, match=f"{name} must "):
                Settings.from_env({name: url})
    for name in ("SEMCACHE_UPSTREAM_URL", "SEMCACHE_EMBED_URL"):   # an empty fallback is no fallback; these are needed
        with pytest.raises(ValueError, match=f"{name} must start with http"):
            Settings.from_env({name: ""})
    for url in ("redis:6379", "http://redis:6379", "", "redis://redis:63790000", "redis://:hunter2/x@redis:6379",
                ":hunter2@redis:6379"):
        code, out = run({"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url})
        assert code == 1 and "SEMCACHE_REDIS_URL must " in out and "hunter2" not in out, url
    for url in ("redis://:pw@redis:6379/0", "rediss://redis", "unix:///run/redis.sock", "redis://[::1]:6379", "redis:///0"):
        assert Settings.from_env({"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url}).redis_url == url
    assert Settings.from_env({"SEMCACHE_REDIS_URL": ""}).store == "memory"   # not used, not checked
    code, out = run({"SEMCACHE_UPSTREAM_URL": "ftp://bob:hunter2@gateway"})
    assert code == 1 and "hunter2" not in out


def test_a_model_url_with_a_query_stops_start_up():
    # httpx adds the path to the end of the URL: with https://gateway/openai?api-version=1 every call went to
    # /openai?api-version=1/v1/chat/completions, the path inside the query, and the gateway answered 404 to each.
    import pytest

    from semcache.config import Settings
    key = "sub" + "-key-123"
    for name in ("SEMCACHE_UPSTREAM_URL", "SEMCACHE_FALLBACK_URL", "SEMCACHE_EMBED_URL"):
        for url in ("https://gateway.example/openai?api-version=1", "http://vllm:8000?", f"http://vllm:8000/?key={key}"):
            with pytest.raises(ValueError, match=f"{name} must not have a query") as refused:
                Settings.from_env({name: url})
            assert key not in str(refused.value)      # a query is where a gateway's key goes
    url = "redis://redis:6379/0?protocol=3"            # redis-py reads its options from the query
    assert Settings.from_env({"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url}).redis_url == url


def test_a_password_in_a_model_url_is_not_logged_with_every_call(monkeypatch, caplog):
    # httpx logs each request it sends at INFO, with the URL, and `semcache serve` shows INFO: a password written
    # into SEMCACHE_UPSTREAM_URL (or the fallback's, or the embedding server's) was in the log once per model call,
    # though `semcache config` and the settings' repr hide it.
    import logging

    import httpx
    import uvicorn

    from semcache.__main__ import main
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    main(["serve"])
    secret = "hunter2" + "-secret"
    model = httpx.Client(base_url=f"http://gateway:{secret}@model:8000",
                         transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))
    with caplog.at_level(logging.INFO, logger="httpx"):
        model.post("/v1/chat/completions", json={})
        model.post("http://model:8000/v1/embeddings", json={})
    assert 'HTTP Request: POST http://gateway:(set)@model:8000/v1/chat/completions "HTTP/1.1 200 OK"' in caplog.text
    assert 'HTTP Request: POST http://model:8000/v1/embeddings "HTTP/1.1 200 OK"' in caplog.text
    assert secret not in caplog.text


def test_a_url_the_http_client_refuses_stops_start_up_by_name():
    # `semcache config` called these fine; then serve ended in a traceback, or every call it made failed.
    for name in ("SEMCACHE_UPSTREAM_URL", "SEMCACHE_FALLBACK_URL", "SEMCACHE_EMBED_URL"):
        for url in ("http://model server:8000", "http://model :8000", "http://mo\ndel:8000", "http://10.0.0.300:8000",
                    "http://xn--a:8000", "http://model:0", "http://bob:hunter2@10.0.0.300"):
            code, out = run({name: url})
            assert code == 1 and out.startswith(f"error: {name} must be a URL with a valid host and port"), (url, out)
            assert "hunter2" not in out
        for url in ("http://model_1.example:8000/openai", "http://mödel:8000", "http://[::1]:8000", "http://10.0.0.3"):
            assert run({name: url})[0] == 0, url


async def test_a_key_that_cannot_be_sent_in_a_header_stops_start_up_by_name():
    # A model server's key outside ASCII stopped `semcache serve` with "'ascii' codec can't encode character" and no
    # variable named, after `semcache config` had called it fine; one with a control character inside started a proxy
    # whose every call was a 502. An admin token outside ASCII matched only clients that send Latin-1, not curl.
    for name in ("SEMCACHE_UPSTREAM_API_KEY", "SEMCACHE_FALLBACK_API_KEY", "SEMCACHE_EMBED_API_KEY",
                 "SEMCACHE_ADMIN_TOKEN"):
        env = {"SEMCACHE_FALLBACK_URL": "http://small:8000"}
        for value in ("cl" + "\u00e9", "one" + "\n" + "two", "a" + "\x07" + "b", "\u201c" + "quoted" + "\u201d"):
            code, out = run({**env, name: value})
            assert (code, out) == (1, f"error: {name} must be printable ASCII: it is sent in a header\n")
        assert run({**env, name: "sk-" + "Az09._~+/="})[0] == 0
    assert run({"SEMCACHE_REDIS_PASSWORD": "mot-de-passe-cl" + "\u00e9"})[0] == 0      # not a header


def test_config_hides_a_redis_password_given_as_a_url_option():
    # redis-py takes the password from the query too; for a unix socket that is the form its documentation shows.
    from semcache.config import Settings
    secret = "hunter2" + "-secret"
    for url, shown in ((f"unix:///run/redis.sock?db=0&password={secret}", "unix:///run/redis.sock?db=0&password=(set)"),
                       (f"rediss://redis:6379/0?password={secret}&ssl_password={secret}&protocol=3",
                        "rediss://redis:6379/0?password=(set)&ssl_password=(set)&protocol=3"),
                       (f"redis://bob:{secret}@redis?password={secret}", "redis://bob:(set)@redis?password=(set)")):
        env = {"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url}
        code, out = run(env)
        assert code == 0 and json.loads(out)["redis_url"] == shown
        assert secret not in repr(Settings.from_env(env))


def test_a_url_with_a_user_and_an_api_key_for_the_same_server_stop_start_up():
    # A request has one Authorization header, and httpx fills it from the URL's user and password: the bearer key was
    # never sent, without a word.
    secret = "hunter2" + "-secret"
    for url, key in (("SEMCACHE_UPSTREAM_URL", "SEMCACHE_UPSTREAM_API_KEY"),
                     ("SEMCACHE_FALLBACK_URL", "SEMCACHE_FALLBACK_API_KEY"),
                     ("SEMCACHE_EMBED_URL", "SEMCACHE_EMBED_API_KEY")):
        for user in (f"bob:{secret}@", "bob@"):
            code, out = run({url: f"http://{user}gateway:8000", key: "sk-" + "1"})
            assert code == 1 and out.startswith(f"error: {key} would not be sent: {url} names a user"), out
            assert secret not in out
            assert run({url: f"http://{user}gateway:8000"})[0] == 0


def test_a_redis_password_in_the_url_and_in_its_own_variable_stops_start_up():
    # redis-py takes what the URL says over what it is given beside it. After a rotation in SEMCACHE_REDIS_PASSWORD the
    # old password in the URL was still the one sent, every call failed, and nothing said why.
    old, new = "old-" + "hunter2", "new-" + "hunter2"
    for url in (f"redis://:{old}@redis:6379/0", f"rediss://bob:{old}@redis", f"unix:///run/redis.sock?password={old}",
                f"redis://redis:6379/0?protocol=3&password={old}"):
        env = {"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url}
        code, out = run({**env, "SEMCACHE_REDIS_PASSWORD": new})
        assert code == 1 and out.startswith("error: SEMCACHE_REDIS_PASSWORD would not be sent: SEMCACHE_REDIS_URL"), out
        assert old not in out and new not in out
        assert run(env)[0] == 0
    for url in ("redis://bob@redis:6379/0", f"rediss://redis?ssl_password={old}"):   # a user; a key file's password
        assert run({"SEMCACHE_STORE": "redis", "SEMCACHE_REDIS_URL": url, "SEMCACHE_REDIS_PASSWORD": new})[0] == 0
