"""Writes deploy/grafana-dashboard.json. Edit the panels here and run `python hack/make_dashboard.py`; a test fails if
the JSON in the repository differs from what this produces."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "deploy" / "grafana-dashboard.json"
DS = {"type": "prometheus", "uid": "${datasource}"}
RATE = "[$__rate_interval]"


def m(name: str, extra: str = "") -> str:
    return name + '{namespace=~"$namespace"' + ("," + extra if extra else "") + "}"


def rate(name: str, by: str = "", extra: str = "") -> str:
    return f"sum{f' by ({by})' if by else ''} (rate({m(name, extra)}{RATE}))"


def quantile(q: float, name: str) -> str:
    return f"histogram_quantile({q}, sum by (le) (rate({m(name + '_bucket')}{RATE})))"


def panel(i, kind, title, targets, x, y, w, h, unit, desc=""):
    return {"id": i, "type": kind, "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
            "targets": [{"refId": chr(65 + n), "expr": e, "legendFormat": legend}
                        for n, (e, legend) in enumerate(targets)]}


HITS = 'result=~"exact|semantic"'
PANELS = [
    panel(1, "stat", "Hit rate",
          [(f"{rate('semcache_requests_total', extra=HITS)} / {rate('semcache_requests_total')}", "")],
          0, 0, 6, 4, "percentunit", "Share of chat requests answered from the cache, exact or semantic."),
    panel(2, "stat", "Tokens saved / s", [(rate("semcache_tokens_saved_total"), "")], 6, 0, 6, 4, "short",
          "Completion tokens served from the cache instead of generated."),
    panel(3, "stat", "Breakers open", [(f"sum({m('semcache_breaker_open')})", "")], 12, 0, 6, 4, "short",
          "Upstreams whose circuit breaker is open, summed over pods."),
    panel(4, "stat", "Answers held", [(f"sum({m('semcache_entries')})", "")], 18, 0, 6, 4, "short",
          "Memory store only: with Redis there is no data; GET /admin/stats counts its answers."),
    panel(5, "timeseries", "Requests by result", [(rate("semcache_requests_total", "result"), "{{result}}")],
          0, 4, 12, 8, "reqps"),
    panel(6, "timeseries", "Bypasses by reason", [(rate("semcache_bypass_total", "reason"), "{{reason}}")],
          12, 4, 12, 8, "reqps"),
    panel(7, "timeseries", "Lookup time (embed + search)",
          [(quantile(0.5, "semcache_lookup_seconds"), "p50"), (quantile(0.99, "semcache_lookup_seconds"), "p99")],
          0, 12, 12, 8, "s"),
    panel(8, "timeseries", "Embedding server",
          [(quantile(0.99, "semcache_embed_seconds"), "p99 seconds"),
           (rate("semcache_embed_errors_total", "kind"), "errors/s: {{kind}}")], 12, 12, 12, 8, "short"),
    panel(9, "timeseries", "Closest stored question's similarity",
          [(quantile(q, "semcache_best_similarity"), f"p{round(q * 100)}") for q in (0.1, 0.5, 0.9)], 0, 20, 12, 8,
          "none", "Where questions land against SEMCACHE_THRESHOLD; a semantic hit needs at least the threshold."),
    panel(10, "timeseries", "Upstream calls by outcome",
          [(rate("semcache_upstream_requests_total", "upstream, outcome"), "{{upstream}} {{outcome}}")],
          12, 20, 12, 8, "reqps"),
    panel(11, "timeseries", "Answers stored and kept out",
          [(rate("semcache_stored_total"), "stored"),
           (rate("semcache_not_stored_total", "reason"), "not stored: {{reason}}")],
          0, 28, 12, 8, "reqps"),
    panel(12, "timeseries", "Refusals and errors",
          [(rate("semcache_guard_refused_total", "check"), "guard: {{check}}"),
           (rate("semcache_store_errors_total", "op"), "store error: {{op}}"),
           (rate("semcache_rejected_total", "reason"), "rejected: {{reason}}")], 12, 28, 12, 8, "reqps"),
    panel(13, "timeseries", "Time until the response starts, p50 by result",
          [(f"histogram_quantile(0.5, sum by (le, result) (rate({m('semcache_request_seconds_bucket')}{RATE})))",
            "{{result}}")], 0, 36, 16, 8, "s",
          "A hit against a miss is what the cache saves per request; a stream counts until its headers."),
    panel(14, "timeseries", "Pods by version", [(f"count by (version) ({m('semcache_build_info')})", "{{version}}")],
          16, 36, 8, 8, "short", "Two lines for more than 30 minutes is a rollout that has not finished "
          "(alert SemcacheVersionsMixed)."),
]

DASHBOARD = {
    "title": "semcache", "uid": "semcache", "schemaVersion": 39, "editable": True, "refresh": "30s",
    "time": {"from": "now-6h", "to": "now"}, "tags": ["semcache", "llm"],
    "templating": {"list": [
        {"name": "datasource", "type": "datasource", "query": "prometheus", "label": "Prometheus"},
        {"name": "namespace", "type": "query", "datasource": DS, "label": "Namespace",
         "query": "label_values(semcache_requests_total, namespace)", "includeAll": True, "multi": True,
         "current": {"text": "All", "value": "$__all"}},
    ]},
    "panels": PANELS,
}


def render() -> str:
    return json.dumps(DASHBOARD, indent=2) + "\n"


if __name__ == "__main__":
    OUT.write_text(render())
