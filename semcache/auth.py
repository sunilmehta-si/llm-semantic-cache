"""Who may use the cache: client API keys, read from a file.

Without SEMCACHE_API_KEYS_FILE anyone who can reach the proxy can use it, as before. With it, a chat request must
carry Authorization: Bearer <key> for one of the keys in the file, or it is refused with 401 before the cache is
looked at. That matters more for a cache than for the model behind it: a stored answer is returned without the
model, or the gateway in front of it, ever seeing the request, so the model's own key check no longer protects
what was asked before.

The file has one key per line, as name:key. The name is what the proxy knows the caller by (for partitioning and
logs); the key itself is kept only as a SHA-256 digest. Blank lines and lines starting with # are skipped.
"""
import hashlib
import logging
import time
from pathlib import Path

from .config import sendable

log = logging.getLogger("semcache")


class KeyFileError(ValueError):
    pass


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


def parse_keys(text: str, source: str = "keys file") -> dict[bytes, str]:
    keys: dict[bytes, str] = {}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, key = line.partition(":")
        name, key = name.strip(), key.strip()
        if not sep or not name or not key:
            raise KeyFileError(f"{source} line {n}: expected name:key")
        if not sendable(key):
            raise KeyFileError(f"{source} line {n}: the key for {name!r} must be printable ASCII: it is sent in a "
                               "header")
        d = _digest(key)
        if d in keys:
            raise KeyFileError(f"{source} line {n}: the key for {name!r} is already used by {keys[d]!r}")
        keys[d] = name
    if not keys:
        raise KeyFileError(f"{source} holds no keys; remove SEMCACHE_API_KEYS_FILE to run without client keys")
    return keys


def read_keys(path: Path) -> dict[bytes, str]:
    try:
        text = path.read_text(encoding="utf-8-sig")   # with or without the mark Windows editors put in front
    except UnicodeDecodeError:
        raise KeyFileError(f"{path} is not UTF-8 text") from None
    return parse_keys(text, str(path))


class ApiKeys:
    """The keys in a file, re-read when the file changes, so a rotated Kubernetes Secret takes effect without a
    restart. The file is looked at no more than once every `recheck` seconds. A change that does not parse keeps the
    keys already loaded (a half-written file must not lock everyone out) and is logged."""

    def __init__(self, path: str, recheck: float = 10.0, clock=time.monotonic, on_reload=None):
        self.path, self.recheck, self.clock, self.on_reload = Path(path), recheck, clock, on_reload
        self.stamp = self._stamp()
        self.keys = read_keys(self.path)
        self.checked = self.clock()

    def _stamp(self):
        st = self.path.stat()
        return st.st_mtime_ns, st.st_size, st.st_ino

    def _maybe_reload(self):
        now = self.clock()
        if now - self.checked < self.recheck:
            return
        self.checked = now
        try:
            stamp = self._stamp()
            if stamp == self.stamp:
                return
            keys = read_keys(self.path)
        except (OSError, KeyFileError) as e:
            log.warning("keeping the %d keys already loaded: %s", len(self.keys), e)
            self._report("error")
            return
        self.keys, self.stamp = keys, stamp
        log.info("loaded %d keys from %s", len(keys), self.path)
        self._report("ok")

    def _report(self, outcome: str):
        if self.on_reload is not None:
            self.on_reload(outcome)

    def caller(self, authorization: str | None) -> str | None:
        """The name for the key in an Authorization header, or None when it is missing or not a known key."""
        self._maybe_reload()
        if not authorization:
            return None
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        return self.keys.get(_digest(token.strip()))
