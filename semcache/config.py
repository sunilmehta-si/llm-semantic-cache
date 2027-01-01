"""Settings, read from SEMCACHE_* environment variables."""
import math
import os
import re
from dataclasses import dataclass, field, fields
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx

from .guard import parse as parse_guard


@dataclass(frozen=True)
class Settings:
    upstream_url: str = "http://localhost:8000"   # OpenAI-compatible server: vLLM, llm-d, Ollama, a gateway
    fallback_url: str = ""                         # second server, tried when the first fails or its breaker is open
    fallback_model: str = ""                       # model name to send to the fallback; empty keeps the request's
    embed_url: str = "http://localhost:8001"       # serves POST /v1/embeddings
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # Bearer tokens semcache sends to each server it calls. Left out of repr() so they never reach a log.
    upstream_api_key: str = field(default="", repr=False)
    fallback_api_key: str = field(default="", repr=False)
    embed_api_key: str = field(default="", repr=False)
    admin_token: str = field(default="", repr=False)  # turns on /admin; sent as Authorization: Bearer
    api_keys_file: str = ""                        # name:key per line; when set, clients must send one of the keys
    partition: str = ""                            # whose answers may be shared: "" all callers, "caller" (the key's
                                                   # name), or "header:NAME" (the value of a request header)
    max_semantic_chars: int = 2000                 # longer questions are matched exactly only (see lookup.py)
    embed_cache_size: int = 10_000                 # vectors of recent questions kept in memory; 0 turns it off
    threshold: float = 0.95                        # cosine similarity at or above which a stored answer is reused
    guard: str = ""                                # checks a semantic hit must pass: numbers, negation (see guard.py)
    ttl_seconds: int = 3600
    store: str = "memory"                          # memory or redis
    redis_url: str = "redis://localhost:6379/0"
    redis_password: str = field(default="", repr=False)  # so the password need not sit in SEMCACHE_REDIS_URL
    redis_timeout: float = 0.5                     # seconds per Redis call; past it the request skips the cache
    max_entries: int = 50_000                      # memory store only; the oldest entries go first
    max_temperature: float = 0.0                   # requests sampled hotter than this are not cached
    breaker_failures: int = 5
    breaker_reset_seconds: float = 30.0
    forward_headers: str = "x-request-id,traceparent,tracestate"  # client headers passed on to the model
    stream_usage: bool = True                      # ask the model for usage on streamed misses (and hide it from
                                                   # clients that did not ask), so their saved tokens are counted
    access_log: bool = False                       # one JSON line per chat request on the semcache.access logger
    max_body_bytes: int = 4 * 1024 * 1024          # larger request bodies are refused with 413 before parsing
    upstream_timeout: float = 120.0
    embed_timeout: float = 2.0

    def __repr__(self) -> str:
        # Secrets are left out (repr=False); a password written into a URL is hidden, so neither reaches a log.
        shown = ", ".join(f"{f.name}={hide_password(getattr(self, f.name))!r}" for f in fields(self) if f.repr)
        return f"Settings({shown})"

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        values = {}
        for f in fields(cls):
            name = "SEMCACHE_" + f.name.upper()
            raw = env.get(name)
            if raw is None:
                continue
            try:
                # A value read from a file or a Secret often ends in a newline. A Redis password may hold spaces.
                values[f.name] = _parse(type(f.default), raw.strip("\r\n" if f.name == "redis_password" else None))
            except ValueError:
                raise ValueError(f"{name} must be {_KINDS[type(f.default)]}, got {raw!r}") from None
        s = cls(**values)
        s.validate()
        return s

    def validate(self):
        """Refuse settings that would start a proxy that cannot work, naming the variable to fix."""
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"SEMCACHE_THRESHOLD must be in (0, 1], got {self.threshold}")
        parse_guard(self.guard)
        if self.store not in ("memory", "redis"):
            raise ValueError(f"SEMCACHE_STORE must be memory or redis, got {self.store!r}")
        for name in ("ttl_seconds", "max_entries", "max_body_bytes", "max_semantic_chars", "breaker_failures",
                     "breaker_reset_seconds", "upstream_timeout", "embed_timeout", "redis_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"SEMCACHE_{name.upper()} must be above 0, got {getattr(self, name)}")
        if self.embed_cache_size < 0:
            raise ValueError(f"SEMCACHE_EMBED_CACHE_SIZE must be 0 or more, got {self.embed_cache_size}")
        if self.max_temperature < 0:
            raise ValueError(f"SEMCACHE_MAX_TEMPERATURE must be 0 or more, got {self.max_temperature}")
        if self.partition not in ("", "caller") and not (self.partition.startswith("header:")
                                                          and self.partition[len("header:"):].strip()):
            raise ValueError(f"SEMCACHE_PARTITION must be empty, caller or header:NAME, got {self.partition!r}")
        if self.partition == "caller" and not self.api_keys_file:
            raise ValueError("SEMCACHE_PARTITION=caller needs SEMCACHE_API_KEYS_FILE: the caller is the key's name")
        secret = {"authorization", "cookie", "proxy-authorization", "x-api-key", "api-key"}
        header = self.partition[len("header:"):].strip().lower() if self.partition.startswith("header:") else ""
        if header and not re.fullmatch(r"[a-z0-9!#$%&'*+.^_`|~-]+", header):   # RFC 9110 5.1
            # No request carries it, so each would be one that names no tenant, and nothing would ever be cached.
            raise ValueError(f"SEMCACHE_PARTITION names {header!r}, which cannot be a header's name")
        if header in secret:
            # The partition is kept with every answer, in plain text: /admin/export writes it out and
            # /admin/cache?partition= takes it, so partitioning by a credential would store the credential.
            raise ValueError(f"SEMCACHE_PARTITION must not be the {header} header: the partition is stored with every "
                             "answer; use SEMCACHE_PARTITION=caller to keep each key's answers apart")
        leaked = secret.intersection(forwarded_headers(self.forward_headers))
        if leaked:
            raise ValueError(f"SEMCACHE_FORWARD_HEADERS must not pass on {', '.join(sorted(leaked))}: the model is "
                             "called with semcache's own key (SEMCACHE_UPSTREAM_API_KEY)")
        # Headers semcache writes for the body it sends (the fallback's model name and stream_options can change
        # it): httpx keeps a header it is given over its own, so a client's Content-Length was the wrong length for
        # the body sent, a Host header named the client's host, and an Accept-Encoding the model honoured.
        framing = {"content-length", "transfer-encoding", "content-type", "content-encoding", "host", "connection",
                   "keep-alive", "te", "upgrade", "expect", "accept-encoding"}
        clash = framing.intersection(forwarded_headers(self.forward_headers))
        if clash:
            raise ValueError(f"SEMCACHE_FORWARD_HEADERS must not pass on {', '.join(sorted(clash))}: semcache "
                             "writes it for the request it sends")
        for name in ("upstream_api_key", "fallback_api_key", "embed_api_key", "admin_token"):
            if not sendable(getattr(self, name)):
                raise ValueError(f"SEMCACHE_{name.upper()} must be printable ASCII: it is sent in a header")
        for name in ("fallback_model", "fallback_api_key"):
            if getattr(self, name) and not self.fallback_url:
                # set for a fallback that does not exist: likely SEMCACHE_FALLBACK_URL was left out or misspelt,
                # and the proxy would start with no fallback at all
                raise ValueError(f"SEMCACHE_{name.upper()} is set but SEMCACHE_FALLBACK_URL is not: there is no "
                                 "fallback to use it")
        for name in ("upstream_url", "fallback_url", "embed_url"):
            url = getattr(self, name)
            if not url and name == "fallback_url":
                continue
            _check_url(name, url, ("http", "https"))
            if urlsplit(url).path.rstrip("/").lower().endswith("/v1"):
                # an OpenAI SDK's base URL; semcache adds /v1/... itself, and every call would go to /v1/v1/...
                raise ValueError(f"SEMCACHE_{name.upper()} must not end in /v1: semcache adds /v1/chat/completions "
                                 f"and /v1/embeddings itself, got {hide_password(url)!r}")
            key = name.replace("_url", "_api_key")
            if getattr(self, key) and "@" in urlsplit(url).netloc:
                # both are an Authorization header, and httpx sends the URL's (Basic) over the one it is given
                raise ValueError(f"SEMCACHE_{key.upper()} would not be sent: SEMCACHE_{name.upper()} names a user, "
                                 "which is sent in its place; set one of the two")
        if self.store == "redis":
            _check_url("redis_url", self.redis_url, ("redis", "rediss", "unix"))
            parts = urlsplit(self.redis_url)
            if self.redis_password and (parts.password or parse_qs(parts.query).get("password")):
                # redis-py takes the URL's password over the one it is given
                raise ValueError("SEMCACHE_REDIS_PASSWORD would not be sent: SEMCACHE_REDIS_URL holds a password, "
                                 "which is sent in its place; set one of the two")


def sendable(key: str) -> bool:
    """Whether every client sends this key as the same bytes in a header. Outside ASCII some send UTF-8, some Latin-1
    and most refuse, and a control character cannot be sent at all."""
    return key.isascii() and key.isprintable()


def _check_url(name: str, url: str, schemes: tuple[str, ...]):
    """Refuse a URL no call can be made to. The messages show the URL only while its password can be told apart."""
    var = f"SEMCACHE_{name.upper()}"
    if not url.startswith(tuple(f"{x}://" for x in schemes)):
        wanted = " or ".join(f"{x}://" for x in schemes)
        got = hide_password(url) if "://" in url or "@" not in url else "(not shown: it may hold a password)"
        raise ValueError(f"{var} must start with {wanted}, got {got!r}")
    if url.startswith("unix://"):
        return   # a socket's path, no host
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port   # .port raises for one that is not a number, or is out of range
    except ValueError as e:
        raise ValueError(f"{var} must be a URL with a valid host and port: {str(e).split(' as ')[0]}") from None
    if url.startswith("http"):
        # What httpx makes of it: an address like 10.0.0.300 or a control character is an error of its own, not a
        # ValueError, so it was a traceback at start-up; a space in the host became part of a name no DNS has.
        try:
            _ = httpx.URL(url).host   # .host decodes an xn-- name, and refuses one that is none
        except (httpx.InvalidURL, ValueError) as e:
            raise ValueError(f"{var} must be a URL with a valid host and port: {e}") from None
        if re.search(r"\s", host or ""):
            raise ValueError(f"{var} must be a URL with a valid host and port: there is a space in the host")
        if port == 0:
            raise ValueError(f"{var} must be a URL with a valid host and port: port 0 cannot be called")
    if not host and url.startswith("http"):   # redis:///0 is localhost to redis-py
        raise ValueError(f"{var} must name a host, got {hide_password(url)!r}")
    if "?" in url and url.startswith("http"):
        # httpx puts the path at the end of the URL: https://gateway/openai?api-version=1 was called as
        # /openai?api-version=1/v1/chat/completions. The URL is not shown: a query is where a gateway's key goes.
        raise ValueError(f"{var} must not have a query (the part from the ?): semcache adds /v1/chat/completions "
                         "and /v1/embeddings to the URL, and they would end up inside the query")


# Kubernetes gives every pod variables for each Service in its namespace, named after the Service: one called
# "semcache" brings SEMCACHE_PORT, SEMCACHE_SERVICE_HOST, SEMCACHE_PORT_8080_TCP_ADDR and so on, and one called
# "semcache-redis" brings SEMCACHE_REDIS_PORT, SEMCACHE_REDIS_SERVICE_HOST, ... They are not settings and not typos.
# (deploy/semcache.yaml turns them off with enableServiceLinks: false; this is for pods that do not.)
_SERVICE_LINKS = re.compile(
    r"SEMCACHE_([A-Z0-9_]+_)?(SERVICE_HOST|SERVICE_PORT(_.*)?|PORT(_\d+_(TCP|UDP|SCTP)(_.*)?)?)$")


def unknown_variables(env=None) -> list[str]:
    """SEMCACHE_* variables that are not settings: most likely a typo (SEMCACHE_TRESHOLD) that would otherwise be
    ignored without a word, leaving the default in force."""
    env = os.environ if env is None else env
    known = {"SEMCACHE_" + f.name.upper() for f in fields(Settings)}
    return sorted(k for k in env if k.startswith("SEMCACHE_") and k not in known
                  and not k.startswith("SEMCACHE_TEST_") and not _SERVICE_LINKS.match(k))


def hide_password(value):
    """A URL with its password, if it has one, shown as (set): redis-py reads the password from
    redis://user:PASSWORD@host, and that is how many write it, or from ?password=PASSWORD, the way to give one with
    a unix:// socket. Anything else is returned as it is."""
    if not isinstance(value, str) or "://" not in value:
        return value
    value = re.sub(r"([?&](?:ssl_)?password=)[^&#]+", r"\1(set)", value)
    if "@" not in value:
        return value
    parts = urlsplit(value)
    if parts.password is None:
        return value
    user = parts.username or ""
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit(parts._replace(netloc=f"{user}:(set)@{host}"))


def forwarded_headers(value: str) -> tuple[str, ...]:
    return tuple(h.strip().lower() for h in value.split(",") if h.strip())


_KINDS = {int: "a whole number", float: "a number", str: "text", bool: "true or false"}


def _parse(kind, raw: str):
    if kind is bool:
        v = raw.lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(raw)
    if kind is float:
        v = float(raw)
        if not math.isfinite(v):   # nan compares false with everything, so it slipped past every range check
            raise ValueError(raw)
        return v
    return kind(raw)
