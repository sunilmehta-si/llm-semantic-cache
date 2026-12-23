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


async def test_a_store_outage_does_not_make_every_replica_unready():
    # semcache fails open: with the store down it still answers through the model. A readiness probe on a path
    # that checks the store would take every replica out of the Service at once.
    from tests.test_proxy import BrokenStore, with_store
    readiness = re.search(r"readinessProbe:\s*httpGet: \{path: (\S+),", SEMCACHE).group(1)
    h = with_store(BrokenStore())
    assert (await h.http.get(readiness)).status_code == 200
    assert (await h.ask("What is the refund window?")).status_code == 200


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


def test_only_semcache_may_connect_to_the_trial_redis():
    policy = REDIS.split("kind: NetworkPolicy", 1)[1]
    assert "podSelector:\n    matchLabels: {app.kubernetes.io/name: semcache-redis}" in policy
    assert "policyTypes: [Ingress]" in policy
    assert re.findall(r"matchLabels: \{(.+?)\}", policy) == ["app.kubernetes.io/name: semcache-redis",
                                                             "app.kubernetes.io/name: semcache"]
    assert "{name: redis, containerPort: 6379}" in REDIS and "{port: redis, protocol: TCP}" in policy
    assert "labels: {app.kubernetes.io/name: semcache}" in SEMCACHE.split("template:", 1)[1]
    assert "a pod without semcache's label cannot reach Redis" in (ROOT / "hack/e2e-kind.sh").read_text()


def exported() -> tuple[set[str], dict[str, set[str]]]:
    """Every series name the app can export, and each metric family's label names."""
    from semcache.metrics import Metrics
    names, labels = set(), {}
    for metric in Metrics().registry.collect():
        names.add(metric.name)
        if metric.type == "counter":                 # a labelled counter has no samples until first counted
            names.add(metric.name + "_total")
        if metric.type == "histogram":
            names.update(metric.name + suffix for suffix in ("_bucket", "_count", "_sum"))
        names.update(s.name for s in metric.samples)
    # label names, known before the first sample; prometheus_client keeps them on the metric object
    for metric in vars(Metrics()).values():
        if hasattr(metric, "_labelnames"):
            labels[metric._name] = set(metric._labelnames)
    return names, labels


def test_every_metric_the_alerts_use_is_exported():
    names, _ = exported()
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


def test_the_grafana_dashboard_is_generated_and_uses_real_metrics_and_labels():
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("make_dashboard", ROOT / "hack/make_dashboard.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    text = (ROOT / "deploy/grafana-dashboard.json").read_text()
    assert text == gen.render(), "run python hack/make_dashboard.py"
    names, labels = exported()
    dash = json.loads(text)
    exprs = [t["expr"] for p in dash["panels"] for t in p["targets"]]
    for expr in exprs:
        for metric in re.findall(r"\b(semcache_[a-z_]+)\b", expr):
            assert metric in names, metric
            family = re.sub(r"_(total|bucket|count|sum)$", "", metric)
            for by in re.findall(r"by \(([^)]*)\)", expr):
                wanted = {b.strip() for b in by.split(",")} - {"le"}
                assert wanted <= labels.get(family, set()) | ({"le"} & wanted), (metric, wanted)
            assert 'namespace=~"$namespace"' in expr
    covered = {re.sub(r"_(total|bucket)$", "", n)
               for e in exprs for n in re.findall(r"\b(semcache_[a-z_]+)\b", e)}
    main = {"semcache_requests", "semcache_lookup_seconds", "semcache_best_similarity", "semcache_breaker_open",
            "semcache_request_seconds", "semcache_build_info"}
    assert main <= covered
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    cells = set()
    for p in dash["panels"]:                         # panels never overlap on Grafana's 24-column grid
        g = p["gridPos"]
        assert g["x"] + g["w"] <= 24
        mine = {(x, y) for x in range(g["x"], g["x"] + g["w"]) for y in range(g["y"], g["y"] + g["h"])}
        assert not mine & cells, p["title"]
        cells |= mine


def test_monitoring_yaml_is_generated_and_matches_the_service():
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("make_monitoring", ROOT / "hack/make_monitoring.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    text = (ROOT / "deploy/monitoring.yaml").read_text()
    assert text == gen.render(), "run python hack/make_monitoring.py"
    docs = text.split("\n---\n")
    assert [re.search(r"^kind: (\w+)", d, re.M).group(1) for d in docs] == \
        ["ServiceMonitor", "PrometheusRule", "ConfigMap"]
    # the ServiceMonitor finds the Service by its label and scrapes its named port
    service = next(d for d in SEMCACHE.split("\n---\n") if re.search(r"^kind: Service$", d, re.M))
    assert "labels: {app.kubernetes.io/name: semcache}" in service and "{name: http, port: 8080" in service
    assert "matchLabels: {app.kubernetes.io/name: semcache}" in docs[0] and "port: http, path: /metrics" in docs[0]
    # every alert, and the dashboard as Grafana's sidecar expects it
    alerts = set(re.findall(r"- alert: (\w+)", (ROOT / "deploy/alerts.yaml").read_text()))
    assert alerts and set(re.findall(r"- alert: (\w+)", docs[1])) == alerts
    assert 'grafana_dashboard: "1"' in docs[2]
    embedded = json.loads(json.loads(re.search(r"semcache.json: (.*)$", docs[2], re.M).group(1)))
    assert embedded == json.loads((ROOT / "deploy/grafana-dashboard.json").read_text())


def test_a_counter_an_alert_or_the_hit_rate_reads_starts_at_zero():
    """A labelled counter does not exist until it is first counted, and then it appears at 1: increase() and rate()
    see no step from nothing to 1. A keys file that failed to load on a pod with little traffic raised no alert, and
    the dashboard's hit rate was "No data", not 0%, until the first hit."""
    from semcache.metrics import Metrics
    value = Metrics().registry.get_sample_value
    assert value("semcache_api_keys_reloads_total", {"outcome": "error"}) == 0
    for op in ("get", "search", "put"):
        assert value("semcache_store_errors_total", {"op": op}) == 0
    for result in ("exact", "semantic", "miss", "bypass"):
        assert value("semcache_requests_total", {"result": result}) == 0
