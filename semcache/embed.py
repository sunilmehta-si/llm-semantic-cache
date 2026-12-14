"""Turning a question into a unit-length vector, through any server that speaks POST /v1/embeddings."""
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
