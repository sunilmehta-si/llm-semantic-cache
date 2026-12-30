"""Sending a request to the model: the primary server first, the fallback when it fails or its breaker is open."""
import json
import time
from dataclasses import dataclass

import httpx

from .breaker import CircuitBreaker


def failed(status: int) -> bool:
    """Worth trying elsewhere: the server is overloaded, down or broken. Any 5xx, since what stands in front of a
    model server has its own (Cloudflare's 520 to 524, 529 for overloaded). A 4xx other than 429 is the request's
    fault and would fail on the fallback too, so it goes back to the caller as is."""
    return status == 429 or status >= 500


@dataclass
class Reply:
    status: int
    body: bytes
    content_type: str
    upstream: str   # primary, fallback or none
    seconds: float
    retry_after: str = ""   # the server's own Retry-After, with a 429 or a 503
    renamed: str = ""       # the model asked instead of the one the request names (SEMCACHE_FALLBACK_MODEL)

    def json(self):
        return json.loads(self.body)


class NoUpstream(Exception):
    pass


@dataclass
class Stream:
    """An upstream's 200 streaming response, open. The caller reads it with chunks() and must close it."""
    upstream: str
    response: httpx.Response
    content_type: str
    on_start: object = None  # called once, when the model has begun to write (or ended without a word)
    on_error: object = None  # called when the stream breaks, with whether it had begun
    renamed: str = ""       # as Reply.renamed
    pieces: object = None   # set by begin(): the rest of the stream, and its first piece
    first: bytes = b""

    async def begin(self):
        """Read the first piece, before anything of this stream is sent on. When it does not come the stream is
        closed and the error raised, and another server can still be asked."""
        self.pieces = self.response.aiter_bytes()
        try:
            self.first = await anext(self.pieces, b"")
        except BaseException:   # a client that hung up, too: the connection must not outlive the request
            await self.response.aclose()
            raise

    async def chunks(self):
        """The stream as the model wrote it, decoded: a gateway in front of the model may gzip it (httpx asks for
        gzip), and the client is sent no Content-Encoding header, so raw bytes would reach it compressed."""
        begun = False
        try:
            if self.first:
                begun = True
                if self.on_start is not None:
                    self.on_start()
                yield self.first
            async for data in self.pieces or self.response.aiter_bytes():
                if not begun:
                    begun = True
                    if self.on_start is not None:
                        self.on_start()
                yield data
            if not begun and self.on_start is not None:
                self.on_start()
        except httpx.HTTPError:
            if self.on_error is not None:
                self.on_error(begun)
            raise
        finally:
            await self.response.aclose()


class Target:
    def __init__(self, name: str, client: httpx.AsyncClient, breaker: CircuitBreaker, model: str = ""):
        self.name, self.client, self.breaker, self.model = name, client, breaker, model

    def renamed(self, body: dict) -> str:
        """The model this server is asked for when that is not the one the request names, else ""."""
        return self.model if self.model != body.get("model") else ""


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
                          time.perf_counter() - start, r.headers.get("retry-after", ""), t.renamed(body))
            if failed(r.status_code):
                t.breaker.failure()
                self._report(t.name, str(r.status_code))
                last = reply
                continue
            t.breaker.success()
            # ok is a 200, as for a stream: a redirect (a gateway sending http to https) is no answer either
            self._report(t.name, "ok" if r.status_code == 200 else str(r.status_code))
            return reply
        if last is None:
            raise NoUpstream("every upstream's circuit breaker is open")
        return last

    async def stream(self, body: dict, headers: dict | None = None) -> "Stream | Reply":
        """Like chat(), for a streaming request: the fallback and the breakers act before the first byte of the
        answer, and the answer is then passed on as the model writes it. Once streaming has started there is nothing
        to fall back to; a stream that breaks is cut off for the client too. A 200 is not yet a
        success for the breaker: servers send it before the engine has written anything, so the first piece is, and
        a stream that breaks or times out before it is a failure. With another server to ask, the first piece is
        waited for here, so such a failure falls back as a refused call does."""
        last: Reply | None = None
        for t in self.targets:
            if not t.breaker.allow():
                self._report(t.name, "breaker-open")
                continue
            payload = dict(body, model=t.model) if t.model else body
            start = time.perf_counter()
            try:
                req = t.client.build_request("POST", "/v1/chat/completions", json=payload, headers=headers)
                r = await t.client.send(req, stream=True)
            except httpx.HTTPError as e:
                t.breaker.failure()
                self._report(t.name, "error")
                msg = {"error": {"message": f"{type(e).__name__} from {t.name}", "type": "upstream_error"}}
                last = Reply(502, json.dumps(msg).encode(), "application/json", t.name, time.perf_counter() - start)
                continue
            ctype = r.headers.get("content-type", "application/json")
            if r.status_code != 200:
                try:
                    content = await r.aread()
                except httpx.HTTPError as e:   # the error body broke off: as much a failed call as a refused one
                    t.breaker.failure()
                    self._report(t.name, "error")
                    msg = {"error": {"message": f"{type(e).__name__} from {t.name}", "type": "upstream_error"}}
                    last = Reply(502, json.dumps(msg).encode(), "application/json", t.name,
                                 time.perf_counter() - start)
                    continue
                finally:
                    await r.aclose()
                reply = Reply(r.status_code, content, ctype, t.name, time.perf_counter() - start,
                              r.headers.get("retry-after", ""))
                if failed(r.status_code):
                    t.breaker.failure()
                    self._report(t.name, str(r.status_code))
                    last = reply
                    continue
                t.breaker.success()
                self._report(t.name, str(r.status_code))
                return reply

            def broke(begun: bool, t=t):
                if not begun:
                    t.breaker.failure()
                self._report(t.name, "stream-broken")

            st = Stream(t.name, r, ctype, on_start=t.breaker.success, on_error=broke, renamed=t.renamed(body))
            if t is not self.targets[-1]:
                try:
                    await st.begin()
                except httpx.HTTPError as e:
                    t.breaker.failure()
                    self._report(t.name, "error")
                    msg = {"error": {"message": f"{type(e).__name__} from {t.name}", "type": "upstream_error"}}
                    last = Reply(502, json.dumps(msg).encode(), "application/json", t.name,
                                 time.perf_counter() - start)
                    continue
            self._report(t.name, "ok")
            return st
        if last is None:
            raise NoUpstream("every upstream's circuit breaker is open")
        return last

    async def aclose(self):
        for t in self.targets:
            await t.client.aclose()
