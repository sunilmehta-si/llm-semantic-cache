"""Sending a request to the model: the primary server first, the fallback when it fails or its breaker is open."""
import json
import time
from dataclasses import dataclass

import httpx

from .breaker import CircuitBreaker

# Worth trying elsewhere: the server is overloaded, down or broken. A 4xx other than 429 is the request's fault
# and would fail on the fallback too, so it goes back to the caller as is.
RETRYABLE = {429, 500, 502, 503, 504}


@dataclass
class Reply:
    status: int
    body: bytes
    content_type: str
    upstream: str   # primary, fallback or none
    seconds: float

    def json(self):
        return json.loads(self.body)


class NoUpstream(Exception):
    pass


class Target:
    def __init__(self, name: str, client: httpx.AsyncClient, breaker: CircuitBreaker, model: str = ""):
        self.name, self.client, self.breaker, self.model = name, client, breaker, model


class Upstream:
    def __init__(self, targets: list[Target], on_result=None):
        self.targets = targets
        self.on_result = on_result

    def _report(self, name: str, outcome: str):
        if self.on_result is not None:
            self.on_result(name, outcome)

    async def chat(self, body: dict, headers: dict | None = None) -> Reply:
        last: Reply | None = None
        for t in self.targets:
            if not t.breaker.allow():
                self._report(t.name, "breaker-open")
                continue
            payload = dict(body, model=t.model) if t.model else body
            start = time.perf_counter()
            try:
                r = await t.client.post("/v1/chat/completions", json=payload, headers=headers)
            except httpx.HTTPError as e:
                t.breaker.failure()
                self._report(t.name, "error")
                msg = {"error": {"message": f"{type(e).__name__} from {t.name}", "type": "upstream_error"}}
                last = Reply(502, json.dumps(msg).encode(), "application/json", t.name, time.perf_counter() - start)
                continue
            reply = Reply(r.status_code, r.content, r.headers.get("content-type", "application/json"), t.name,
                          time.perf_counter() - start)
            if r.status_code in RETRYABLE:
                t.breaker.failure()
                self._report(t.name, str(r.status_code))
                last = reply
                continue
            t.breaker.success()
            self._report(t.name, "ok" if r.status_code < 400 else str(r.status_code))
            return reply
        if last is None:
            raise NoUpstream("every upstream's circuit breaker is open")
        return last

    async def aclose(self):
        for t in self.targets:
            await t.client.aclose()
