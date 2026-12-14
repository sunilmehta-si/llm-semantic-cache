"""The admin API, for operators: what the cache holds, and taking answers out of it.

Off unless SEMCACHE_ADMIN_TOKEN is set: without it every /admin path is a 404, so a proxy exposed to clients
exposes nothing more. With it, each call must carry Authorization: Bearer <token>. The token is separate from the
client keys: a client key can never flush the cache.
"""
import hmac

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .store import MemoryStore


def install(app: FastAPI, s, store, upstream, flight):
    token = s.admin_token.encode()

    def allowed(request: Request) -> JSONResponse | None:
        if not token:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        scheme, _, given = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(given.strip().encode(), token):
            return JSONResponse({"error": {"message": "admin token required", "type": "invalid_request_error"}},
                                status_code=401, headers={"www-authenticate": "Bearer"})
        return None

    @app.get("/admin/stats")
    async def stats(request: Request):
        if (refused := allowed(request)) is not None:
            return refused
        return {
            "store": "memory" if isinstance(store, MemoryStore) else "redis",
            "entries": await store.size(),
            "in_flight": flight.in_flight(),
            "breakers": {t.name: t.breaker.state for t in upstream.targets},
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
        return {"removed": await store.delete(model=model, partition=partition)}
