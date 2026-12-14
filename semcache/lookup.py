"""Deciding how a request is answered: bypass, exact hit, semantic hit, or miss. Calls nothing but the store and
the embedding server, so the same decision serves a real request and an operator's dry run (/admin/lookup)."""
import time
from dataclasses import dataclass

import numpy as np

from .embed import EmbedError
from .guard import conflict
from .keys import CacheKey, bypass_reason, cache_key
from .store import Entry


@dataclass
class Decision:
    result: str                         # exact, semantic, miss or bypass
    reason: str = ""                    # why a bypass
    key: CacheKey | None = None
    vec: np.ndarray | None = None
    entry: Entry | None = None          # the answer to serve, on a hit
    closest: Entry | None = None        # the closest stored question in the scope, hit or not
    similarity: float | None = None     # its cosine similarity
    refused_by: str = ""                # the guard check that turned a semantic hit into a miss


def partition_of(s, headers, caller: str | None) -> str | None:
    """The tenant whose answers this request may share, "" when every caller shares, None when the request names
    no tenant although the settings require one."""
    if s.partition == "caller":
        return caller or ""
    if s.partition.startswith("header:"):
        return headers.get(s.partition[len("header:"):].strip().lower(), "").strip() or None
    return ""


class NoMetrics:
    """Stands in for Metrics on a dry run, so looking at the cache does not count as a request in /metrics."""

    class _Any:
        def labels(self, *a):
            return self

        def inc(self, *a):
            pass

        def observe(self, *a):
            pass

    def __getattr__(self, name):
        return self._Any()


async def decide(body: dict, headers, caller: str | None, *, s, store, embedder, guards, m) -> Decision:
    reason = bypass_reason(body, s.max_temperature, headers)
    if reason:
        return Decision("bypass", reason)
    partition = partition_of(s, headers, caller)
    if partition is None:   # no tenant named: sharing an answer could leak it, so do not cache
        return Decision("bypass", "no-partition")

    key = cache_key(body, s.embed_model, partition)
    start = time.perf_counter()
    try:
        entry = await store.get(key.exact)
    except Exception:  # Redis down, timed out, or a corrupt entry: answer without the cache
        m.store_errors.labels("get").inc()
        return Decision("bypass", "store-error", key)
    if entry is not None:
        return Decision("exact", key=key, entry=entry, closest=entry, similarity=1.0)
    try:
        vec = await embedder.embed(key.question)
    except EmbedError:
        return Decision("bypass", "embed-error", key)
    try:
        found = await store.search(key.space, vec)
    except Exception:
        m.store_errors.labels("search").inc()
        return Decision("bypass", "store-error", key)
    m.lookup.observe(time.perf_counter() - start)
    d = Decision("miss", key=key, vec=vec)
    if found is not None:
        d.closest, d.similarity = found
        m.similarity.observe(d.similarity)
        if d.similarity >= s.threshold:
            why = conflict(key.question, d.closest.question, guards)
            if why is None:
                d.result, d.entry = "semantic", d.closest
            else:
                d.refused_by = why
                m.guarded.labels(why).inc()
    return d
