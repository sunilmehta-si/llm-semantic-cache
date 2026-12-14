"""Turning a question into a unit-length vector, through any server that speaks POST /v1/embeddings."""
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
    """Calls an OpenAI-compatible embeddings endpoint (vLLM --task embed, Ollama, text-embeddings-inference)."""

    def __init__(self, base_url: str, model: str, timeout: float, client: httpx.AsyncClient | None = None,
                 api_key: str = ""):
        self.model = model
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers)

    async def embed(self, text: str) -> np.ndarray:
        try:
            r = await self.client.post("/v1/embeddings", json={"model": self.model, "input": text})
            r.raise_for_status()
            return unit(r.json()["data"][0]["embedding"])
        except EmbedError:
            raise
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            raise EmbedError(f"{type(e).__name__}: {e}") from e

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

    def _report(self, result: str):
        if self.on_result is not None:
            self.on_result(result)

    async def embed(self, text: str) -> np.ndarray:
        v = self.vectors.get(text)
        if v is not None:
            self.vectors.move_to_end(text)
            self._report("hit")
            return v
        v = await self.inner.embed(text)
        v.setflags(write=False)
        self.vectors[text] = v
        while len(self.vectors) > self.size:
            self.vectors.popitem(last=False)
        self._report("miss")
        return v

    async def aclose(self):
        if hasattr(self.inner, "aclose"):
            await self.inner.aclose()
