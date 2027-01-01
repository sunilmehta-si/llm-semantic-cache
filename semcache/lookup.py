"""Deciding how a request is answered: bypass, exact hit, semantic hit, or miss. Calls nothing but the store and
the embedding server, so the same decision serves a real request and an operator's dry run (/admin/lookup)."""
import re
import time
from dataclasses import dataclass

import numpy as np

from .embed import EmbedError
from .guard import conflict
from .keys import CacheKey, bypass_reason, cache_control, cache_key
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
    too_old: bool = False               # a stored answer was found but is older than the client's max-age


# Vectors hold 32-bit numbers, so the cosine of a vector with itself comes out up to a few ten-millionths off 1.
# Within this it is 1: at SEMCACHE_THRESHOLD=1 the same vector is a hit, whichever way the last digit was rounded.
SAME = 1e-6

_MAX_AGE = re.compile(r"(?:^|,)\s*max-age\s*=\s*\"?(\d+)\"?\s*(?:,|$)")


def max_age(headers) -> float | None:
    """Cache-Control: max-age=N from the client: it accepts stored answers at most N seconds old. A request with
    max-age=0 always reaches the model, and its answer is stored for the next request (no-cache would neither look
    nor store)."""
    m = _MAX_AGE.search(cache_control(headers))
    return float(m.group(1)) if m else None


def partition_of(s, headers, caller: str | None) -> str | None:
    """The tenant whose answers this request may share, "" when every caller shares, None when the request names
    no tenant although the settings require one."""
    if s.partition == "caller":
        return caller or ""
    if s.partition.startswith("header:"):
        return _utf8(headers.get(s.partition[len("header:"):].strip().lower(), "")).strip() or None
    return ""


def _utf8(value: str) -> str:
    """A header's text as it was sent. The server reads the bytes as Latin-1, so a UTF-8 name arrives garbled, and is
    not found under the name an operator gives /admin/cache?partition=. Text that is not UTF-8 read as Latin-1 is
    returned as it is."""
    try:
        return value.encode("latin-1").decode()
    except UnicodeError:
        return value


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
    oldest = max_age(headers)
    now = getattr(store, "clock", time.time)()   # the clock the store stamps answers with
    start = time.perf_counter()
    try:
        entry = await store.get(key.exact)
    except Exception:  # Redis down, timed out, or a corrupt entry: answer without the cache
        m.store_errors.labels("get").inc()
        return Decision("bypass", "store-error", key)
    def stale(e) -> bool:
        return oldest is not None and (oldest == 0 or now - e.created > oldest)

    too_old = False
    if entry is not None and stale(entry):
        entry, too_old = None, True
    if entry is not None:
        return Decision("exact", key=key, entry=entry, closest=entry, similarity=1.0)
    if len(key.question) > s.max_semantic_chars:
        # Embedding models read a few hundred tokens (bge-small and all-minilm 512, many 8,192) and Ollama, TEI
        # with truncation and others cut the rest off without saying so: two long questions that start alike (the
        # same pasted document, a different instruction at the end) get the same vector and similarity 1.0. Past
        # the limit only an exact match is safe; the answer is stored without a vector.
        m.long_questions.inc()
        if too_old:
            m.too_old.inc()
        return Decision("miss", "long-question", key=key, too_old=too_old)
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
    d = Decision("miss", key=key, vec=vec, too_old=too_old)
    if too_old:
        m.too_old.inc()
    if found is not None:
        d.closest, d.similarity = found
        if abs(d.similarity - 1.0) < SAME:
            d.similarity = 1.0
        m.similarity.observe(d.similarity)
        if d.similarity >= s.threshold:
            why = conflict(key.question, d.closest.question, guards)
            if why is None and stale(d.closest):
                if not d.too_old:                   # counted once a request, not again for the same entry
                    m.too_old.inc()
                d.too_old = True
            elif why is None:
                d.result, d.entry = "semantic", d.closest
            else:
                d.refused_by = why
                m.guarded.labels(why).inc()
    return d
