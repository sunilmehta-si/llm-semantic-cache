import asyncio
import json
import os
import zlib

import httpx
import numpy as np
import pytest

from semcache.app import create_app
from semcache.breaker import CircuitBreaker
from semcache.config import Settings
from semcache.embed import EmbedError, unit
from semcache.metrics import Metrics
from semcache.store import MemoryStore, RedisStore
from semcache.upstream import Target, Upstream


class FakeEmbedder:
    """Vectors chosen by the test: a question set to an angle lies in the first two of 64 dimensions, so the cosine
    between two set questions is exactly cos(angle difference). Any other question gets a random direction, seeded
    by its text, which is close to orthogonal to everything else."""

    def __init__(self):
        self.angles: dict[str, float] = {}
        self.calls = 0
        self.fail = False
        self.delay = 0.0     # seconds per call, as a real embedding server takes

    def set(self, text: str, degrees: float):
        self.angles[text] = degrees

    async def embed(self, text: str):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise EmbedError("embedding server down")
        if text in self.angles:
            a = np.radians(self.angles[text])
            return unit([np.cos(a), np.sin(a)] + [0.0] * 62)
        return unit(np.random.default_rng(zlib.crc32(text.encode())).standard_normal(64))


def completion(content="It is 30 days.", finish="stop", completion_tokens=7, model="m"):
    return {"id": "chatcmpl-1", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 12, "completion_tokens": completion_tokens,
                      "total_tokens": 12 + completion_tokens}}


class FakeModel:
    """An OpenAI-compatible server behind httpx.MockTransport. Counts calls; replies or fails as told."""

    def __init__(self, name="primary"):
        self.name = name
        self.calls = 0
        self.bodies = []
        self.headers = []
        self.status = 200
        self.doc = completion()
        self.delay = 0.0
        self.raise_error = False
        self.chunk_delay = 0.0
        self.break_after = None      # streaming: raise a read error after this many events

    async def events(self, body):
        """The doc as a model server streams it: role, then the content a word at a time, the finish_reason, usage
        when asked, [DONE]. Written out here rather than with semcache.sse so the proxy is tested against an
        independent stream."""
        doc, sent = self.doc, 0
        head = {"id": doc["id"], "object": "chat.completion.chunk", "created": 1, "model": doc["model"]}
        c = doc["choices"][0]
        pieces = [{"role": "assistant"}] + [{"content": w} for w in c["message"]["content"].split(" ")]
        pieces = [p if i in (0, len(pieces) - 1) or "content" not in p else {"content": p["content"] + " "}
                  for i, p in enumerate(pieces)]
        evs = [{**head, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in pieces]
        evs.append({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": c["finish_reason"]}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            evs.append({**head, "choices": [], "usage": doc["usage"]})
        for e in evs:
            if self.break_after is not None and sent >= self.break_after:
                raise httpx.ReadError("peer closed connection without sending complete message body")
            if self.chunk_delay:
                await asyncio.sleep(self.chunk_delay)
            yield b"data: " + json.dumps(e).encode() + b"\n\n"
            sent += 1
        yield b"data: [DONE]\n\n"

    async def handler(self, request: httpx.Request):
        self.calls += 1
        self.bodies.append(json.loads(request.content))
        self.headers.append(request.headers)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raise_error:
            raise httpx.ConnectError("connection refused", request=request)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "overloaded"}})
        body = self.bodies[-1]
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=self.events(body))
        return httpx.Response(200, json=self.doc)

    def client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler), base_url="http://model")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def make_store(kind: str, ttl=3600, max_entries=1000, clock=None):
    if kind == "memory":
        return MemoryStore(ttl, max_entries, clock=clock or Clock())
    import redis.asyncio as aioredis
    url = os.environ.get("SEMCACHE_TEST_REDIS_URL")
    if not url:
        pytest.skip("SEMCACHE_TEST_REDIS_URL not set")
    return RedisStore(aioredis.from_url(url), ttl, prefix="semcache-test-" + os.urandom(4).hex())


@pytest.fixture(params=["memory", "redis"])
def store_kind(request):
    return request.param


class Harness:
    def __init__(self, store_kind="memory", fallback=False, **overrides):
        self.settings = Settings(**{"threshold": 0.95, "breaker_failures": 3, "breaker_reset_seconds": 30.0,
                                    **overrides})
        self.embedder = FakeEmbedder()
        self.primary = FakeModel("primary")
        self.fallback = FakeModel("fallback") if fallback else None
        self.clock = Clock()
        self.store = make_store(store_kind, ttl=self.settings.ttl_seconds, max_entries=self.settings.max_entries)
        def breaker():
            return CircuitBreaker(self.settings.breaker_failures, self.settings.breaker_reset_seconds, self.clock)

        targets = [Target("primary", self.primary.client(), breaker())]
        if fallback:
            targets.append(Target("fallback", self.fallback.client(), breaker(), model="small-model"))
        self.metrics = Metrics()
        self.app = create_app(self.settings, embedder=self.embedder, store=self.store, upstream=Upstream(targets),
                              metrics=self.metrics)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://semcache")

    async def ask(self, question, system="You are a support bot.", history=(), headers=None, **fields):
        msgs = [{"role": "system", "content": system}, *history, {"role": "user", "content": question}]
        body = {"model": "m", "temperature": 0, "messages": msgs, **fields}
        return await self.http.post("/v1/chat/completions", json=body, headers=headers or {})

    def metric(self, name, **labels):
        v = self.metrics.registry.get_sample_value(name, labels or None)
        return 0.0 if v is None else v


@pytest.fixture
def harness():
    return Harness
