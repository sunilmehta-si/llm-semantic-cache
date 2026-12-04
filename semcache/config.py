"""Settings, read from SEMCACHE_* environment variables."""
import os
from dataclasses import dataclass, fields

from .guard import parse as parse_guard


@dataclass(frozen=True)
class Settings:
    upstream_url: str = "http://localhost:8000"   # OpenAI-compatible server: vLLM, llm-d, Ollama, a gateway
    fallback_url: str = ""                         # second server, tried when the first fails or its breaker is open
    fallback_model: str = ""                       # model name to send to the fallback; empty keeps the request's
    embed_url: str = "http://localhost:8001"       # serves POST /v1/embeddings
    embed_model: str = "BAAI/bge-small-en-v1.5"
    threshold: float = 0.95                        # cosine similarity at or above which a stored answer is reused
    guard: str = ""                                # checks a semantic hit must pass: numbers, negation (see guard.py)
    ttl_seconds: int = 3600
    store: str = "memory"                          # memory or redis
    redis_url: str = "redis://localhost:6379/0"
    max_entries: int = 50_000                      # memory store only; the oldest entries go first
    max_temperature: float = 0.0                   # requests sampled hotter than this are not cached
    breaker_failures: int = 5
    breaker_reset_seconds: float = 30.0
    upstream_timeout: float = 120.0
    embed_timeout: float = 2.0

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        values = {}
        for f in fields(cls):
            raw = env.get("SEMCACHE_" + f.name.upper())
            if raw is None:
                continue
            values[f.name] = type(f.default)(raw)
        s = cls(**values)
        if not 0.0 < s.threshold <= 1.0:
            raise ValueError(f"SEMCACHE_THRESHOLD must be in (0, 1], got {s.threshold}")
        parse_guard(s.guard)
        if s.store not in ("memory", "redis"):
            raise ValueError(f"SEMCACHE_STORE must be memory or redis, got {s.store!r}")
        return s
