"""The proxy: POST /v1/chat/completions, answered from the cache when it can be and by the model when it cannot.

Order of checks for one request:
  1. bypass rules (streaming, tools, sampling, Cache-Control: no-cache, ...) -> straight to the model
  2. exact match on scope + normalised question                           -> stored answer, no embedding call
  3. embed the question, closest stored question in the same scope
     with cosine similarity >= threshold                                  -> stored answer
  4. miss: one call to the model per identical in-flight request (single-flight), through the circuit breakers
     and the fallback; a complete answer (finish_reason "stop") from the model the request names is stored
If the embedding server or the store fails, the request is answered by the model as if the cache were not there
(fail open): a cache outage costs hit rate, never availability.
"""
import asyncio
import math
import time
from contextlib import asynccontextmanager
from http.cookiejar import DefaultCookiePolicy

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import accesslog, admin
from .auth import ApiKeys
from .breaker import CircuitBreaker
from .config import Settings, forwarded_headers
from .embed import CachedEmbedder, OpenAIEmbedder
from .guard import parse as parse_guard
from .keys import read_json, writable
from .lookup import decide
from .metrics import Metrics
from .singleflight import SingleFlight
from .sse import Assembler, DropUsage, replay
from .store import MemoryStore, RedisStore
from .upstream import NoUpstream, Reply, Stream, Target, Upstream


def storable(reply: Reply) -> str | None:
    """Why this answer must not be cached, or None when it may be."""
    if reply.status != 200:
        return "status"
    if reply.renamed:   # it would be served as the answer of the model the request names, long after the outage
        return "fallback-model"
    try:
        doc = reply.json()
    except (ValueError, RecursionError):
        return "bad-json"
    return storable_doc(doc)


def storable_doc(doc) -> str | None:
    choices = doc.get("choices") if isinstance(doc, dict) else None
    if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) for c in choices):
        return "bad-json"
    for c in choices:
        if c.get("finish_reason") != "stop":
            return "finish-reason"     # cut off by max_tokens, a content filter, or a tool call
        if not isinstance(c.get("message"), dict):
            return "bad-json"
        if c["message"].get("tool_calls"):
            return "tool-calls"
    try:
        writable(doc)                  # or every hit on it would be a 500
    except (ValueError, RecursionError):
        return "bad-json"
    return None


def completion_tokens(doc: dict) -> int:
    """The tokens a stored answer took to generate, 0 when the model did not say so in a number."""
    usage = doc.get("usage")
    n = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return n if isinstance(n, int) and n > 0 else 0


class ModelStream(StreamingResponse):
    """A model's stream on its way to the client, closed however the response ends. A client that hangs up while a
    piece is being sent cancels the response with its body generator suspended (or not started), so the generator's
    own clean-up does not run. With the access log on, each such client kept a connection to the model, and the
    model went on writing to it."""

    def __init__(self, st: Stream, content, headers: dict):
        super().__init__(content, media_type=st.content_type, headers=headers)
        self.st = st

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.st.response.aclose()


def bearer(key: str) -> dict:
    return {"authorization": f"Bearer {key}"} if key else {}


def build_upstream(s: Settings, metrics: Metrics) -> Upstream:
    def client(url, key):
        # No limit on connections: each answers a client that is connected here already, and it is the model server
        # that knows how many requests it can take. With httpx's 100, a request past them waited in semcache until
        # the timeout, was a 502, and counted against a healthy model.
        c = httpx.AsyncClient(base_url=url, timeout=s.upstream_timeout, headers=bearer(key),
                              limits=httpx.Limits(max_connections=None, max_keepalive_connections=100))
        # Nor does it keep cookies: one set in answer to a caller would go out with every other caller's requests, and
        # a load balancer's sticky-session cookie would send them all to one replica.
        c.cookies.jar.set_policy(DefaultCookiePolicy(allowed_domains=[]))
        return c

    targets = [Target("primary", client(s.upstream_url, s.upstream_api_key),
                      CircuitBreaker(s.breaker_failures, s.breaker_reset_seconds))]
    if s.fallback_url:
        targets.append(Target("fallback", client(s.fallback_url, s.fallback_api_key),
                              CircuitBreaker(s.breaker_failures, s.breaker_reset_seconds), s.fallback_model))
    return Upstream(targets, lambda name, outcome: metrics.upstream.labels(name, outcome).inc())


def build_store(s: Settings):
    if s.store == "redis":
        import redis.asyncio as aioredis
        # Without timeouts a Redis that stops answering (a failover, a full network buffer) holds every request on
        # its first store call forever, and failing open never happens. With them a stalled Redis costs at most
        # this long, then the request is a store-error bypass.
        extra = {"password": s.redis_password} if s.redis_password else {}
        client = aioredis.from_url(s.redis_url, socket_timeout=s.redis_timeout,
                                   socket_connect_timeout=s.redis_timeout, **extra)
        return RedisStore(client, s.ttl_seconds)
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
    storing: set[asyncio.Task] = set()   # streamed answers being written; asyncio itself keeps only weak references
    if not isinstance(store, MemoryStore):
        # Only the memory store can count its answers cheaply; for a shared store the gauge would read 0 on every
        # pod (and "Answers held: 0" on the dashboard). /admin/stats counts a shared store's answers.
        m.registry.unregister(m.entries)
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
    if s.access_log:
        accesslog.install(app)

    def answer(reply: Reply, result: str, extra: dict | None = None) -> Response:
        headers = {"x-semcache": result, "x-semcache-upstream": reply.upstream, **(extra or {})}
        if reply.retry_after:     # a client told to slow down needs to know for how long
            headers["retry-after"] = reply.retry_after
        return Response(reply.body, status_code=reply.status, media_type=reply.content_type, headers=headers)

    def cached(entry, result: str, similarity: float, body: dict) -> Response:
        m.requests.labels(result).inc()
        m.tokens_saved.inc(completion_tokens(entry.response))
        headers = {"x-semcache": result, "x-semcache-similarity": f"{similarity:.4f}",
                   "x-semcache-age": str(int(getattr(store, "clock", time.time)() - entry.created))}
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
        the client continues through the model server. Lines of one header are joined (tracestate may come on
        several), and values are passed as the bytes they came as: httpx refuses text outside ASCII."""
        return {h: ", ".join(request.headers.getlist(h)).encode("latin-1") for h in passed_on if h in request.headers}

    async def forward(body: dict, reason: str, headers: dict) -> Response:
        m.requests.labels("bypass").inc()
        m.bypass.labels(reason).inc()
        try:
            if body.get("stream"):
                reply = await upstream.stream(body, headers)
            else:
                reply = await upstream.chat(body, headers)
        except NoUpstream as e:
            return unavailable(e, "bypass", {"x-semcache-bypass": reason})
        if isinstance(reply, Stream):
            return streamed(reply, "bypass", {"x-semcache-bypass": reason})
        return answer(reply, "bypass", {"x-semcache-bypass": reason})

    def streamed(st: Stream, result: str, extra: dict | None = None, tee=None, drop_usage=False) -> Response:
        """Pass a model's stream on as it arrives. tee, if given, sees every piece and is told whether the stream
        finished (it is given the exception otherwise): as soon as [DONE] is read, in a task of its own, since a
        client may hang up the moment it has read [DONE] itself, and that cancels this response. drop_usage hides
        the usage event semcache asked for on the client's behalf."""
        hide = DropUsage() if drop_usage else None
        m.streams.labels(st.upstream).inc()

        async def body():
            closing = None
            try:
                async for data in st.chunks():
                    if tee is not None and closing is None:
                        tee.feed(data)
                        if tee.done:
                            closing = asyncio.ensure_future(tee.close(None))
                            storing.add(closing)
                            closing.add_done_callback(storing.discard)
                    if hide is not None:
                        data = hide.feed(data)
                    if data:
                        yield data
            except Exception as e:
                if tee is not None and closing is None:
                    await tee.close(e)
                raise
            if hide is not None and (rest := hide.flush()):
                yield rest
            if closing is not None:
                await asyncio.shield(closing)
            elif tee is not None:
                await tee.close(None)

        headers = {"x-semcache": result, "x-semcache-upstream": st.upstream, "cache-control": "no-cache",
                   **(extra or {})}
        return ModelStream(st, body(), headers)

    def unavailable(e: Exception, result: str, extra: dict | None = None) -> Response:
        """The 503 for a request no model server could be asked about. It says what the cache did, as every other
        answer does: without x-semcache it was timed as "rejected" while the request counter had it as a miss.
        Retry-After is a whole number of seconds: the time until the first server is tried again, rounded up, since 0
        tells every client to come back at once."""
        wait = max(1, math.ceil(min(t.breaker.wait() for t in upstream.targets)))
        return JSONResponse({"error": {"message": str(e), "type": "upstream_unavailable"}}, status_code=503,
                            headers={"x-semcache": result, **(extra or {}),
                                     "retry-after": str(wait)})

    def too_large() -> Response:
        return JSONResponse({"error": {"message": f"request body is over {s.max_body_bytes} bytes",
                                       "type": "invalid_request_error"}}, status_code=413)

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

        @property
        def done(self) -> bool:
            return self.a.done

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
            return unavailable(e, "miss")
        if isinstance(reply, Reply):
            m.not_stored.labels("status").inc()
            return answer(reply, "miss")
        if reply.renamed:   # another model's answer: see storable()
            m.not_stored.labels("fallback-model").inc()
            return streamed(reply, "miss", drop_usage=add_usage)
        return streamed(reply, "miss", tee=StoreWhenComplete(key, vec), drop_usage=add_usage)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        start = time.perf_counter()
        response = await answer_chat(request)
        m.request_seconds.labels(response.headers.get("x-semcache", "rejected")).observe(time.perf_counter() - start)
        return response

    async def answer_chat(request: Request):
        caller = keys.caller(request.headers.get("authorization")) if keys is not None else None
        request.state.caller = caller
        if keys is not None and caller is None:
            m.rejected.labels("unauthorized").inc()
            return unauthorized()
        raw = await read_body(request)
        if raw is None:
            m.rejected.labels("too-large").inc()
            return too_large()
        try:
            body = read_json(raw)
        except (ValueError, RecursionError):   # ValueError covers bad JSON, bad UTF-8 and text that is not Unicode
            m.rejected.labels("bad-json").inc()
            return JSONResponse({"error": {"message": "body is not JSON", "type": "invalid_request_error"}}, 400)
        if not isinstance(body, dict):
            m.rejected.labels("bad-json").inc()
            return JSONResponse({"error": {"message": "body must be a JSON object", "type": "invalid_request_error"}},
                                400)
        d = await decide(body, request.headers, caller, s=s, store=store, embedder=embedder, guards=guards, m=m)
        if d.result == "bypass":
            return await forward(body, d.reason, pass_on(request))
        if d.entry is not None:
            return cached(d.entry, d.result, d.similarity, body)
        key, vec = d.key, d.vec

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
            return unavailable(e, "miss")
        m.requests.labels("miss").inc()
        if shared:
            m.shared.inc()
        return answer(reply, "miss", {"x-semcache-shared": "1"} if shared else None)

    admin.install(app, s, store, upstream, flight, embedder, guards, keys)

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
            m.breaker.labels(t.name).set(0 if t.breaker.state == "closed" else 1)
        if isinstance(store, MemoryStore):
            m.entries.set(await store.size())
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    return app
