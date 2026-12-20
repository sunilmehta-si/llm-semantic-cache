"""Turning a question into a unit-length vector, through any server that speaks POST /v1/embeddings."""
import asyncio
import time
from collections import OrderedDict

import httpx
import numpy as np


class EmbedError(Exception):
    pass


def unit(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if v.ndim != 1 or n == 0.0 or not np.isfinite(n):
        raise EmbedError("embedding is empty, zero or not finite")
    return v / n


class OpenAIEmbedder:
    """Calls an OpenAI-compatible embeddings endpoint (vLLM --task embed, Ollama, text-embeddings-inference).

    on_call, if given, is told how long each call took and how it ended: ok, timeout, connect, status-NNN or
    bad-response. The embedding server sits on every cacheable request's path, so its latency is the cache's."""

    def __init__(self, base_url: str, model: str, timeout: float, client: httpx.AsyncClient | None = None,
                 api_key: str = "", on_call=None):
        self.model = model
        self.on_call = on_call
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers)

    def _report(self, start: float, outcome: str):
        if self.on_call is not None:
            self.on_call(time.perf_counter() - start, outcome)

    async def embed(self, text: str) -> np.ndarray:
        start = time.perf_counter()
        try:
            r = await self.client.post("/v1/embeddings", json={"model": self.model, "input": text})
        except httpx.TimeoutException as e:
            self._report(start, "timeout")
            raise EmbedError(f"{type(e).__name__}: {e}") from e
        except httpx.HTTPError as e:
            self._report(start, "connect")
            raise EmbedError(f"{type(e).__name__}: {e}") from e
        if r.status_code != 200:
            self._report(start, f"status-{r.status_code}")
            raise EmbedError(f"embedding server answered {r.status_code}")
        try:
            v = unit(r.json()["data"][0]["embedding"])
        except (EmbedError, KeyError, IndexError, TypeError, ValueError) as e:
            self._report(start, "bad-response")
            raise EmbedError(f"{type(e).__name__}: {e}") from e
        self._report(start, "ok")
        return v

    async def aclose(self):
        await self.client.aclose()


class CachedEmbedder:
    """Remembers the vectors of the last `size` questions, so the same text is embedded once.

    An exact hit needs no vector, but the same question is embedded again whenever it misses: asked under another
    system prompt or by another tenant, refused by the guard, or repeated after an answer that could not be stored
    (cut off, an error). Vectors are read-only once stored, and keyed by the text as sent."""

    def __init__(self, inner, size: int, on_result=None):
        self.inner, self.size, self.on_result = inner, size, on_result
        self.vectors: OrderedDict[str, np.ndarray] = OrderedDict()
        self.pending: dict[str, asyncio.Task] = {}   # texts being embedded now, so identical misses share one call

    def _report(self, result: str):
        if self.on_result is not None:
            self.on_result(result)

    async def embed(self, text: str) -> np.ndarray:
        v = self.vectors.get(text)
        if v is not None:
            self.vectors.move_to_end(text)
            self._report("hit")
            return v
        task = self.pending.get(text)
        if task is not None:   # the same text is being embedded for another request: wait for that call
            v = await asyncio.shield(task)
            self._report("hit")
            return v
        task = self.pending[text] = asyncio.ensure_future(self._embed(text))
        # retrieved, so a failure every waiter stopped waiting for does not log "never retrieved"
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        v = await asyncio.shield(task)
        self._report("miss")
        return v

    async def _embed(self, text: str) -> np.ndarray:
        """One call to the embedding server, as its own task: a caller that disconnects does not cancel the vector
        the others wait for. A failure is shared by those waiting and not remembered."""
        try:
            v = await self.inner.embed(text)
        finally:
            if self.pending.get(text) is asyncio.current_task():
                del self.pending[text]
        v.setflags(write=False)
        self.vectors[text] = v
        while len(self.vectors) > self.size:
            self.vectors.popitem(last=False)
        return v

    async def aclose(self):
        if hasattr(self.inner, "aclose"):
            await self.inner.aclose()
