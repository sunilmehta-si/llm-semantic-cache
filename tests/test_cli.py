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
