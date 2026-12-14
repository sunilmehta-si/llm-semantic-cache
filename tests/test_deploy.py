"""The Kubernetes manifests agree with the code: settings that exist, probes on real paths, a key file that can be
rotated, the Redis CI tests against."""
import re
from dataclasses import fields
from pathlib import Path

from semcache.config import Settings
from tests.conftest import Harness

ROOT = Path(__file__).resolve().parents[1]
SEMCACHE = (ROOT / "deploy/semcache.yaml").read_text()
REDIS = (ROOT / "deploy/redis.yaml").read_text()


def test_every_variable_the_manifest_sets_is_a_setting():
    known = {"SEMCACHE_" + f.name.upper() for f in fields(Settings)}
    used = set(re.findall(r"\b(SEMCACHE_[A-Z_]+)\b", SEMCACHE))
    assert used and used <= known, used - known


def test_the_configmap_is_a_valid_configuration():
    data = dict(re.findall(r"^  (SEMCACHE_[A-Z_]+): (.+)$", SEMCACHE, re.M))
    env = {k: v.strip('"') for k, v in data.items()}
    s = Settings.from_env(env)
    assert s.store == "redis" and s.partition == "caller" and s.access_log is True


def test_probes_point_at_real_paths():
    paths = {r.path for r in Harness().app.routes}
    for probe in re.findall(r"httpGet: \{path: (\S+),", SEMCACHE):
        assert probe in paths


def test_the_key_file_is_mounted_as_a_directory_so_rotation_reaches_the_pod():
    keys_file = re.search(r"SEMCACHE_API_KEYS_FILE: (\S+)", SEMCACHE).group(1)
    mount = re.search(r"\{name: keys, mountPath: (\S+),", SEMCACHE).group(1)
    assert keys_file == mount + "/api-keys"
    assert not re.search(r"^\s*[-{ ]*subPath:", SEMCACHE, re.M) and "subPath:" not in SEMCACHE


def test_the_container_runs_as_the_image_user():
    user = re.search(r"useradd --uid (\d+)", (ROOT / "Dockerfile").read_text()).group(1)
    assert f"runAsUser: {user}" in SEMCACHE


def test_the_trial_redis_is_the_one_ci_tests_against():
    ci = re.search(r"image:\s*(redis:\S+)", (ROOT / ".github/workflows/ci.yml").read_text()).group(1)
    assert f"image: {ci}" in REDIS
    assert re.search(r"SEMCACHE_REDIS_URL: redis://semcache-redis:6379/0", SEMCACHE)
    assert "name: semcache-redis" in REDIS


def test_every_metric_the_alerts_use_is_exported():
    from semcache.metrics import Metrics
    names = set()
    for metric in Metrics().registry.collect():
        names.add(metric.name)
        if metric.type == "counter":                 # a labelled counter has no samples until first counted
            names.add(metric.name + "_total")
        if metric.type == "histogram":
            names.update(metric.name + suffix for suffix in ("_bucket", "_count", "_sum"))
        names.update(s.name for s in metric.samples)
    alerts = (ROOT / "deploy/alerts.yaml").read_text()
    used = set(re.findall(r"\b(semcache_[a-z_]+)\b", alerts))
    assert used and used <= names, used - names


def test_shutdown_fits_in_the_grace_period():
    grace = int(re.search(r"terminationGracePeriodSeconds: (\d+)", SEMCACHE).group(1))
    pre_stop = int(re.search(r"sleep: \{seconds: (\d+)\}", SEMCACHE).group(1))
    graceful = float(re.search(r'--graceful-timeout, "(\d+)"', SEMCACHE).group(1))
    assert pre_stop + graceful < grace


def test_readme_kubernetes_section_names_files_that_exist():
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## Run it on Kubernetes", 1)[1].split("\n## ", 1)[0]
    for name in re.findall(r"`([a-z.]+\.yaml)`", section):
        assert (ROOT / "deploy" / name).exists(), name
    assert "kubectl apply -f deploy/redis.yaml -f deploy/semcache.yaml" in section
    for alert in ("every upstream down", "a breaker open", "unreadable keys file", "breaking streams"):
        assert alert in section
    alerts = (ROOT / "deploy/alerts.yaml").read_text()
    for name in ("SemcacheEveryUpstreamDown", "SemcacheUpstreamBreakerOpen", "SemcacheApiKeysFileUnreadable",
                 "SemcacheStreamsBreaking", "SemcacheEmbeddingFailing", "SemcacheStoreFailing"):
        assert f"alert: {name}" in alerts
