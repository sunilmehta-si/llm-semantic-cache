"""The admin API, for operators: what the cache holds, and taking answers out of it.

Off unless SEMCACHE_ADMIN_TOKEN is set: without it every /admin path is a 404, so a proxy exposed to clients
exposes nothing more. With it, each call must carry Authorization: Bearer <token>. The token is separate from the
client keys: a client key can never flush the cache.
"""
import base64
import hmac
import json
import math
import time

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .embed import EmbedError, unit
from .keys import CacheKey, read_json
from .lookup import NoMetrics, decide
from .sse import replay
from .store import MemoryStore


class StoreFailed(Exception):
    """A store call an admin request needs did not work: Redis unreachable, timed out, or refusing the command."""


async def ask_store(call):
    """A chat request goes on without the store; an operator's call is about the store, and is told what failed."""
    try:
        return await call
    except Exception as e:
        raise StoreFailed(f"the store failed: {type(e).__name__}: {e}") from e


def check_servable(response):
    """Raise unless an imported response can be served both ways a stored answer is: as JSON and as a stream. One
    whose choices, message or usage has the wrong type, or that holds NaN, would be a 500 for every request it is a
    hit for."""
    if not isinstance(response, dict):
        raise ValueError("response is not an object")
    JSONResponse(response)
    replay(response, include_usage=True)
    for c in response.get("choices") or []:
        if not isinstance((c.get("message") or {}).get("content"), str | list | None):
            raise ValueError("content is not text")
    if int((response.get("usage") or {}).get("completion_tokens") or 0) < 0:
        raise ValueError("completion_tokens is negative")


def install(app: FastAPI, s, store, upstream, flight, embedder=None, guards=(), keys=None):
    token = s.admin_token.encode()

    def allowed(request: Request) -> JSONResponse | None:
        if not token:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        scheme, _, given = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(given.strip().encode(), token):
            return JSONResponse({"error": {"message": "admin token required", "type": "invalid_request_error"}},
                                status_code=401, headers={"www-authenticate": "Bearer"})
        return None

    @app.exception_handler(StoreFailed)
    async def store_failed(_request: Request, e: StoreFailed):
        return JSONResponse({"error": {"message": str(e), "type": "store_unavailable"}}, status_code=503)

    @app.get("/admin/stats")
    async def stats(request: Request):
        if (refused := allowed(request)) is not None:
            return refused
        return {
            "version": __version__,
            "store": "memory" if isinstance(store, MemoryStore) else "redis",
            "entries": await ask_store(store.size()),
            "in_flight": flight.in_flight(),
            "breakers": {t.name: t.breaker.state for t in upstream.targets},
            # how many client keys are in force: after a rotation, whether the new file was taken
            "api_keys": len(keys.keys) if keys is not None else None,
            "embed_cache": ({"entries": len(embedder.vectors), "size": embedder.size}
                            if hasattr(embedder, "vectors") else None),
            "settings": {"threshold": s.threshold, "guard": s.guard, "partition": s.partition,
                         "ttl_seconds": s.ttl_seconds, "embed_model": s.embed_model,
                         "max_temperature": s.max_temperature},
        }

    @app.delete("/admin/cache")
    async def delete(request: Request, model: str | None = None, partition: str | None = None):
        """Remove answers: a model's (after a new version is deployed, its old answers are stale), a tenant's (when
        it leaves, or asks for its data to be erased), both, or with neither given every answer."""
        if (refused := allowed(request)) is not None:
            return refused
        if model is None and partition is None and request.query_params.get("all") != "true":
            return JSONResponse({"error": {"message": "give model=, partition=, or all=true to remove every answer",
                                           "type": "invalid_request_error"}}, status_code=400)
        if model == "" or partition == "":
            # An unset shell variable, most likely. Without partitioning every answer's partition is "", so taking
            # it as a value removed the whole cache.
            return JSONResponse({"error": {"message": "model= and partition= must not be empty",
                                           "type": "invalid_request_error"}}, status_code=400)
        return {"removed": await ask_store(store.delete(model=model, partition=partition))}

    @app.post("/admin/lookup")
    async def lookup(request: Request, partition: str = ""):
        """What the cache would do with this chat request, without calling the model or counting a request: the
        result, the closest stored question and its similarity, the threshold, and the guard check that refused
        a hit. For tuning the threshold on the questions users actually ask. ?partition= names the tenant, and is
        needed when answers are kept by caller."""
        if (refused := allowed(request)) is not None:
            return refused
        try:
            body = read_json(await request.body())
        except (ValueError, RecursionError):
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "body must be a chat request", "type": "invalid_request_error"}},
                                status_code=400)
        if s.partition == "caller" and not partition:
            # A chat request always has a caller here (without a key it is a 401), so there is nothing to look up: the
            # answer was a "miss", from a partition no request can be in.
            return JSONResponse({"error": {"message": "answers are kept by caller: give partition=, the name of the "
                                                      "key to look up as", "type": "invalid_request_error"}},
                                status_code=400)
        headers = dict(request.headers)
        headers.pop("cache-control", None)
        if s.partition.startswith("header:"):
            headers[s.partition[len("header:"):].strip().lower()] = partition
        d = await decide(body, headers, partition or None, s=s, store=store, embedder=embedder, guards=guards,
                         m=NoMetrics())
        out = {"result": d.result, "threshold": s.threshold}
        if d.reason:
            out["reason"] = d.reason
        if d.closest is not None:
            out["closest"] = {"question": d.closest.question, "similarity": round(d.similarity, 4),
                              "age_seconds": int(time.time() - d.closest.created)}
        if d.refused_by:
            out["refused_by"] = d.refused_by
        return out

    @app.get("/admin/export")
    async def export(request: Request):
        """Every live answer as JSON lines, with its vector, for /admin/import: to carry a memory store across a
        restart, or move answers from one store to another. Holds every tenant's questions and answers; treat the
        file like the cache itself."""
        if (refused := allowed(request)) is not None:
            return refused
        await ask_store(store.ping())   # before the 200 goes out: after it, a failure can only cut the file short

        async def lines():
            async for exact, e, vec in store.items():
                row = {"exact": exact, "space": e.scope, "question": e.question, "response": e.response,
                       "created": e.created, "model": e.model, "partition": e.partition,
                       "vector": base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode()
                       if vec is not None else None}
                yield json.dumps(row, separators=(",", ":")) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/admin/import")
    async def import_(request: Request):
        """Load answers written by /admin/export. An answer past the TTL is skipped; the others keep their age, so
        they expire when they would have. One the store already holds a fresher answer for is skipped too: a pod
        answers requests before its import runs, and an old file must not undo that. A line that does not parse is
        counted and skipped, not fatal, and so is one whose vector is zero, not finite, or of another length than the
        vectors already in its scope (which stopped the import with a 500 halfway)."""
        if (refused := allowed(request)) is not None:
            return refused
        now = getattr(store, "clock", time.time)()
        counts = {"imported": 0, "expired": 0, "older": 0, "bad": 0}
        buf = b""

        async def load(line: bytes):
            if not line.strip():
                return
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("not a JSON object")
                # Text where text is compared: a question that is not would reach the guard on a later request (a
                # 500 for a user), and a model or partition that is not could never be removed by ?model= or
                # ?partition=.
                if not all(isinstance(row.get(f, ""), str) for f in ("exact", "space", "question", "model",
                                                                      "partition")) or not row["exact"]:
                    raise ValueError("a field that must be text is not")
                key = CacheKey(scope=row["space"], exact=row["exact"], question=row["question"], space=row["space"],
                               model=row.get("model", ""), partition=row.get("partition", ""))
                # Unit length again: a dot product is compared with the threshold as a cosine, and a vector twice as
                # long would score a loosely related question above it.
                vec = unit(np.frombuffer(base64.b64decode(row["vector"]), dtype=np.float32)) \
                    if row.get("vector") else None
                created, response = float(row["created"]), row["response"]
                if not math.isfinite(created):   # json.loads takes NaN and Infinity; int(inf) was a 500 in Redis
                    raise ValueError("created is not a time")
                # A time ahead of this clock (another pod's, skewed) would keep the answer past the TTL.
                created = min(created, now)
                check_servable(response)
                if vec is not None and (d := await ask_store(store.dim(key.space))) is not None and d != len(vec):
                    raise ValueError(f"vector of {len(vec)} numbers in a space of {d}")
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError, EmbedError):
                counts["bad"] += 1
                return
            if now - created >= s.ttl_seconds:
                counts["expired"] += 1
                return
            held = await ask_store(store.get(key.exact))
            if held is not None and held.created > created:
                counts["older"] += 1
                return
            await ask_store(store.put(key, vec, response, created=created))
            counts["imported"] += 1

        async for chunk in request.stream():
            buf += chunk
            *done, buf = buf.split(b"\n")
            for line in done:
                await load(line)
        await load(buf)
        return counts
