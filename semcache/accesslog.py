"""One JSON line per chat request, saying what the cache did: for log search, where /metrics only has totals.

The line never holds the question, the answer or a key: a log is read by more people than the cache is.

  {"ts": "2026-12-14T10:02:03.120Z", "status": 200, "result": "semantic", "similarity": 0.9712,
   "upstream": null, "caller": "shop-a", "ms": 3.4, "request_id": "r-1"}

For a streamed answer `ms` is the time to the response headers, not to the end of the stream.
"""
import json
import logging
import time
from datetime import UTC, datetime

log = logging.getLogger("semcache.access")


def install(app):
    @app.middleware("http")
    async def access_log(request, call_next):
        if request.url.path != "/v1/chat/completions":
            return await call_next(request)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:   # the server answers it with a 500 once this is raised again
            write(request, 500, {}, start)
            raise
        write(request, response.status_code, response.headers, start)
        return response

    def write(request, status, h, start):
        sim = h.get("x-semcache-similarity")
        line = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "status": status,
            "result": h.get("x-semcache"),
            "reason": h.get("x-semcache-bypass"),
            "similarity": float(sim) if sim else None,
            "upstream": h.get("x-semcache-upstream"),
            "shared": h.get("x-semcache-shared") == "1",
            "caller": getattr(request.state, "caller", None),
            "ms": round((time.perf_counter() - start) * 1000, 1),
            "request_id": request.headers.get("x-request-id"),
        }
        log.info(json.dumps({k: v for k, v in line.items() if v not in (None, False)}, separators=(", ", ": ")))
