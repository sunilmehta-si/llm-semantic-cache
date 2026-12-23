"""Prometheus metrics. Each app gets its own registry, so tests and multiple apps in one process do not collide."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self):
        r = self.registry = CollectorRegistry()
        self.requests = Counter("semcache_requests_total", "Chat requests by cache result", ["result"], registry=r)
        self.bypass = Counter("semcache_bypass_total", "Requests sent straight to the model, by reason", ["reason"],
                              registry=r)
        self.upstream = Counter("semcache_upstream_requests_total", "Calls to each upstream by outcome",
                                ["upstream", "outcome"], registry=r)
        self.streams = Counter("semcache_upstream_streams_total",
                               "Streamed answers the model started sending, by upstream; stream-broken in "
                               "semcache_upstream_requests_total counts the ones that broke off", ["upstream"],
                               registry=r)
        self.shared = Counter("semcache_singleflight_shared_total",
                              "Misses that waited for an identical in-flight request instead of calling the model",
                              registry=r)
        self.stored = Counter("semcache_stored_total", "Answers written to the cache", registry=r)
        self.not_stored = Counter("semcache_not_stored_total", "Answers not cached, by reason", ["reason"], registry=r)
        self.tokens_saved = Counter("semcache_tokens_saved_total",
                                    "Completion tokens served from the cache instead of generated", registry=r)
        self.guarded = Counter("semcache_guard_refused_total",
                               "Semantic hits refused because the questions differ in a way the guard checks",
                               ["check"], registry=r)
        self.similarity = Histogram("semcache_best_similarity", "Cosine similarity of the closest stored question",
                                    buckets=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99,
                                             1.0), registry=r)
        self.lookup = Histogram("semcache_lookup_seconds", "Time to embed and search, per cacheable request",
                                buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
                                registry=r)
        self.breaker = Gauge("semcache_breaker_open", "1 from a breaker's opening until a trial succeeds", ["upstream"],
                             registry=r)
        self.store_errors = Counter("semcache_store_errors_total",
                                    "Store calls that failed; the request was answered without the cache",
                                    ["op"], registry=r)
        self.rejected = Counter("semcache_rejected_total", "Requests refused before reaching the cache or the model",
                                ["reason"], registry=r)
        self.key_reloads = Counter("semcache_api_keys_reloads_total",
                                   "Re-reads of SEMCACHE_API_KEYS_FILE after it changed, by outcome (ok, error)",
                                   ["outcome"], registry=r)
        self.embed_cache = Counter("semcache_embed_cache_total",
                                   "Question vectors looked up in the embedding cache, by result (hit, miss)",
                                   ["result"], registry=r)
        self.embed_seconds = Histogram("semcache_embed_seconds", "Calls to the embedding server, by duration",
                                       buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
                                       registry=r)
        self.embed_errors = Counter("semcache_embed_errors_total",
                                    "Embedding calls that failed, by how (timeout, connect, status-NNN, bad-response)",
                                    ["kind"], registry=r)
        self.too_old = Counter("semcache_max_age_refused_total",
                               "Stored answers not served because they were older than the client's max-age",
                               registry=r)
        self.long_questions = Counter("semcache_long_questions_total",
                                      "Questions over SEMCACHE_MAX_SEMANTIC_CHARS: matched exactly, never by meaning",
                                      registry=r)
        self.entries = Gauge("semcache_entries", "Answers held (memory store)", registry=r)
        self.request_seconds = Histogram(
            "semcache_request_seconds",
            "Chat requests, from arrival until the response starts (a stream's headers, before its first chunk), "
            "by result (exact, semantic, miss, bypass, rejected)", ["result"],
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
            registry=r)
        from . import __version__
        self.build_info = Gauge("semcache_build_info", "Always 1; the version label says which semcache is running",
                                ["version"], registry=r)
        self.build_info.labels(__version__).set(1)
        # A labelled counter does not exist until it is first counted, and rate() and increase() see no step when it
        # then appears at 1. The ones an alert or the dashboard's hit rate reads by label start at 0.
        for counter, values in ((self.requests, ("exact", "semantic", "miss", "bypass")),
                                (self.store_errors, ("get", "search", "put")),
                                (self.key_reloads, ("ok", "error"))):
            for v in values:
                counter.labels(v)
