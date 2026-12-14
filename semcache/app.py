"""The proxy: POST /v1/chat/completions, answered from the cache when it can be and by the model when it cannot.

Order of checks for one request:
  1. bypass rules (streaming, tools, sampling, Cache-Control: no-cache, ...) -> straight to the model
  2. exact match on scope + normalised question                           -> stored answer, no embedding call
  3. embed the question, closest stored question in the same scope
     with cosine similarity >= threshold                                  -> stored answer
  4. miss: one call to the model per identical in-flight request (single-flight), through the circuit breakers
     and the fallback; a complete answer (finish_reason "stop") is stored
If the embedding server or the store fails, the request is answered by the model as if the cache were not there
(fail open): a cache outage costs hit rate, never availability.
"""
import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import admin
from .auth import ApiKeys
from .breaker import CircuitBreaker
from .config import Settings, forwarded_headers
from .embed import CachedEmbedder, EmbedError, OpenAIEmbedder
from .guard import conflict
from .guard import parse as parse_guard
from .keys import bypass_reason, cache_key
from .metrics import Metrics
from .singleflight import SingleFlight
from .sse import Assembler, DropUsage, replay
from .store import MemoryStore, RedisStore
from .upstream import NoUpstream, Reply, Stream, Target, Upstream


def storable(reply: Reply) -> str | None:
    """Why this answer must not be cached, or None when it may be."""
    if reply.status != 200:
        return "status"
    try:
        doc = reply.json()
    except ValueError:
        return "bad-json"
    return storable_doc(doc)


def storable_doc(doc) -> str | None:
    try:
        choices = doc["choices"]
    except (KeyError, TypeError):
        return "bad-json"
    if not choices:
        return "bad-json"
    for c in choices:
        if c.get("finish_reason") != "stop":
            return "finish-reason"     # cut off by max_tokens, a content filter, or a tool call
        if (c.get("message") or {}).get("tool_calls"):
            return "tool-calls"
    return None


def bearer(key: str) -> dict:
    return {"authorization": f"Bearer {key}"} if key else {}


def build_upstream(s: Settings, metrics: Metrics) -> Upstream:
    def client(url, key):
        return httpx.AsyncClient(base_url=url, timeout=s.upstream_timeout, headers=bearer(key))

    targets = [Target("primary", client(s.upstream_url, s.upstream_api_key),
                      CircuitBreaker(s.breaker_failures, s.breaker_reset_seconds))]
    if s.fallback_url:
        targets.append(Target("fallback", client(s.fallback_url, s.fallback_api_key),
                              CircuitBreaker(s.breaker_failures, s.breaker_reset_seconds), s.fallback_model))
    return Upstream(targets, lambda name, outcome: metrics.upstream.labels(name, outcome).inc())


def build_store(s: Settings):
    if s.store == "redis":
        import redis.asyncio as aioredis
        return RedisStore(aioredis.from_url(s.redis_url), s.ttl_seconds)
    return MemoryStore(s.ttl_seconds, s.max_entries)


def create_app(settings: Settings | None = None, *, embedder=None, store=None, upstream=None,
               metrics: Metrics | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    m = metrics or Metrics()
    guards = parse_guard(s.guard)
    def embed_call(seconds: float, outcome: str):
        m.embed_seconds.observe(seconds)
        if outcome != "ok":
            m.embed_errors.labels(outcome).inc()

    embedder = embedder or OpenAIEmbedder(s.embed_url, s.embed_model, s.embed_timeout, api_key=s.embed_api_key,
                                          on_call=embed_call)
    if s.embed_cache_size:
        embedder = CachedEmbedder(embedder, s.embed_cache_size, lambda result: m.embed_cache.labels(result).inc())
    store = store or build_store(s)
    upstream = upstream or build_upstream(s, m)
    if upstream.on_result is None:
        upstream.on_result = lambda name, outcome: m.upstream.labels(name, outcome).inc()
    flight = SingleFlight()
    passed_on = forwarded_headers(s.forward_headers)
    keys = (ApiKeys(s.api_keys_file, on_reload=lambda outcome: m.key_reloads.labels(outcome).inc())
            if s.api_keys_file else None)

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await upstream.aclose()
        await store.aclose()
        if hasattr(embedder, "aclose"):
            await embedder.aclose()

    app = FastAPI(title="llm-semantic-cache", lifespan=lifespan)
    app.state.settings, app.state.metrics, app.state.store, app.state.flight = s, m, store, flight

    def answer(reply: Reply, result: str, extra: dict | None = None) -> Response:
        headers = {"x-semcache": result, "x-semcache-upstream": reply.upstream, **(extra or {})}
        return Response(reply.body, status_code=reply.status, media_type=reply.content_type, headers=headers)

    def cached(entry, result: str, similarity: float, body: dict) -> Response:
        m.requests.labels(result).inc()
        usage = entry.response.get("usage") or {}
        m.tokens_saved.inc(int(usage.get("completion_tokens") or 0))
        headers = {"x-semcache": result, "x-semcache-similarity": f"{similarity:.4f}",
                   "x-semcache-age": str(int(time.time() - entry.created))}
        if body.get("stream"):   # the stored answer, in the form a streaming client reads
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            async def events():
                for e in replay(entry.response, include_usage):
                    yield e

            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={**headers, "cache-control": "no-cache"})
        return JSONResponse(entry.response, headers=headers)

    def pass_on(request: Request) -> dict:
        """The client headers the model should see too: request ids and trace context, so a trace that starts in
        the client continues through the model server."""
        return {h: request.headers[h] for h in passed_on if h in request.headers}

    async def forward(body: dict, reason: str, headers: dict) -> Response:
        m.requests.labels("bypass").inc()
        m.bypass.labels(reason).inc()
        try:
            if body.get("stream"):
                reply = await upstream.stream(body, headers)
            else:
                reply = await upstream.chat(body, headers)
        except NoUpstream as e:
            return unavailable(e)
        if isinstance(reply, Stream):
            return streamed(reply, "bypass", {"x-semcache-bypass": reason})
        return answer(reply, "bypass", {"x-semcache-bypass": reason})

    def streamed(st: Stream, result: str, extra: dict | None = None, tee=None, drop_usage=False) -> Response:
        """Pass a model's stream on as it arrives. tee, if given, sees every piece and is told at the end whether
        the stream finished (it is given the exception otherwise). drop_usage hides the usage event semcache asked
        for on the client's behalf."""
        hide = DropUsage() if drop_usage else None

        async def body():
            try:
                async for data in st.chunks():
                    if tee is not None:
                        tee.feed(data)
                    if hide is not None:
                        data = hide.feed(data)
                    if data:
                        yield data
            except Exception as e:
                if tee is not None:
                    await tee.close(e)
                raise
            if hide is not None and (rest := hide.flush()):
                yield rest
            if tee is not None:
                await tee.close(None)

        headers = {"x-semcache": result, "x-semcache-upstream": st.upstream, "cache-control": "no-cache",
                   **(extra or {})}
        return StreamingResponse(body(), media_type=st.content_type, headers=headers)

    def unavailable(e: Exception) -> Response:
        return JSONResponse({"error": {"message": str(e), "type": "upstream_unavailable"}}, status_code=503,
                            headers={"retry-after": str(int(s.breaker_reset_seconds))})

    def too_large() -> Response:
        return JSONResponse({"error": {"message": f"request body is over {s.max_body_bytes} bytes",
                                       "type": "invalid_request"}}, status_code=413)

    async def read_body(request: Request) -> bytes | None:
        """The body, or None when it is over the limit. A declared length is checked before reading a byte; a
        chunked body is read only up to the limit."""
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > s.max_body_bytes:
            return None
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > s.max_body_bytes:
                return None
        return bytes(raw)

    def unauthorized() -> Response:
        return JSONResponse({"error": {"message": "missing or unknown API key", "type": "invalid_request_error",
                                       "code": "invalid_api_key"}}, status_code=401,
                            headers={"www-authenticate": "Bearer"})

    class StoreWhenComplete:
        """Watches a streamed miss go by and stores the answer if the stream finished and the answer may be kept."""

        def __init__(self, key, vec):
            self.key, self.vec, self.a = key, vec, Assembler()

        def feed(self, data: bytes):
            self.a.feed(data)

        async def close(self, error):
            if error is not None:
                m.not_stored.labels("stream-broken").inc()
                return
            doc = self.a.complete()
            why = "incomplete-stream" if doc is None else storable_doc(doc)
            if why is not None:
                m.not_stored.labels(why).inc()
                return
            try:
                await store.put(self.key, self.vec, doc)
                m.stored.inc()
            except Exception:
                m.store_errors.labels("put").inc()
                m.not_stored.labels("store-error").inc()

    async def stream_miss(body: dict, key, vec, headers: dict) -> Response:
        """A streaming miss is passed on as the model writes it and stored once it has ended. It is not shared with
        identical requests in flight (single-flight would hold the others' first token until this one finished)."""
        m.requests.labels("miss").inc()
        opts = body.get("stream_options") or {}
        add_usage = s.stream_usage and not opts.get("include_usage")
        if add_usage:
            body = {**body, "stream_options": {**opts, "include_usage": True}}
        try:
            reply = await upstream.stream(body, headers)
        except NoUpstream as e:
            return unavailable(e)
        if isinstance(reply, Reply):
            m.not_stored.labels("status").inc()
            return answer(reply, "miss")
        return streamed(reply, "miss", tee=StoreWhenComplete(key, vec), drop_usage=add_usage)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        caller = keys.caller(request.headers.get("authorization")) if keys is not None else None
        if keys is not None and caller is None:
            m.rejected.labels("unauthorized").inc()
            return unauthorized()
        raw = await read_body(request)
        if raw is None:
            m.rejected.labels("too-large").inc()
            return too_large()
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"error": {"message": "body is not JSON", "type": "invalid_request"}}, 400)
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "body must be a JSON object", "type": "invalid_request"}}, 400)
        reason = bypass_reason(body, s.max_temperature, request.headers)
        if reason:
            return await forward(body, reason, pass_on(request))
        partition = caller if s.partition == "caller" else ""
        if s.partition.startswith("header:"):
            partition = request.headers.get(s.partition[len("header:"):].strip(), "").strip()
            if not partition:   # no tenant named: sharing an answer could leak it, so do not cache
                return await forward(body, "no-partition", pass_on(request))

        key = cache_key(body, s.embed_model, partition)
        start = time.perf_counter()
        try:
            entry = await store.get(key.exact)
        except Exception:  # Redis down, timed out, or a corrupt entry: answer without the cache
            m.store_errors.labels("get").inc()
            return await forward(body, "store-error", pass_on(request))
        if entry is not None:
            return cached(entry, "exact", 1.0, body)
        try:
            vec = await embedder.embed(key.question)
        except EmbedError:
            return await forward(body, "embed-error", pass_on(request))
        try:
            found = await store.search(key.space, vec)
        except Exception:
            m.store_errors.labels("search").inc()
            return await forward(body, "store-error", pass_on(request))
        m.lookup.observe(time.perf_counter() - start)
        if found is not None:
            m.similarity.observe(found[1])
            if found[1] >= s.threshold:
                why = conflict(key.question, found[0].question, guards)
                if why is None:
                    return cached(found[0], "semantic", found[1], body)
                m.guarded.labels(why).inc()

        if body.get("stream"):
            return await stream_miss(body, key, vec, pass_on(request))

        async def generate() -> Reply:
            reply = await upstream.chat(body, pass_on(request))   # a shared call carries the first caller's ids
            why = storable(reply)
            if why is None:
                try:
                    await store.put(key, vec, reply.json())
                    m.stored.inc()
                except Exception:  # the answer is still good; it just is not remembered
                    m.store_errors.labels("put").inc()
                    m.not_stored.labels("store-error").inc()
            else:
                m.not_stored.labels(why).inc()
            return reply

        try:
            reply, shared = await flight.do(key.exact, generate)
        except NoUpstream as e:
            m.requests.labels("miss").inc()
            return unavailable(e)
        m.requests.labels("miss").inc()
        if shared:
            m.shared.inc()
        return answer(reply, "miss", {"x-semcache-shared": "1"} if shared else None)

    admin.install(app, s, store, upstream, flight)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        try:
            await store.ping()
        except Exception as e:  # any store failure means not ready
            return JSONResponse({"status": "store unavailable", "error": type(e).__name__}, status_code=503)
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics_endpoint():
        for t in upstream.targets:
            m.breaker.labels(t.name).set(1 if t.breaker.state == "open" else 0)
        if isinstance(store, MemoryStore):
            m.entries.set(await store.size())
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    return app
