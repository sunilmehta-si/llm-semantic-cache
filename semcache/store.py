"""Where answers live: in process memory, or in Redis 8 (strings for the answers, a vector set per scope).

Both stores answer the same three questions: is this exact request stored, which stored question in this scope is
closest in meaning, and store this one. Vectors are unit length, so a dot product is the cosine similarity.
"""
import asyncio
import heapq
import itertools
import json
import time
from dataclasses import dataclass

import numpy as np

from .keys import CacheKey


@dataclass
class Entry:
    scope: str      # the vector space the entry is searched in (scope + embedding model)
    question: str
    response: dict
    created: float
    model: str = ""
    partition: str = ""


class _Rows:
    """One scope's vectors as the rows of a matrix that grows by doubling, so storing an answer appends one row
    instead of rebuilding the scope's matrix on the next search. With 10,000 answers in a scope that rebuild was
    about half of every miss (p50 5.1 ms before, 2.7 ms after, bench/overhead.py). A removed answer's row is
    zeroed and its key cleared; the matrix is compacted once half its rows are dead. A search on a worker thread
    keeps the array it started with: a grow or a compaction makes a new one."""

    def __init__(self, dim: int):
        self.m = np.empty((16, dim), dtype=np.float32)
        self.keys: list[str | None] = []
        self.row: dict[str, int] = {}
        self.dead = 0

    def __len__(self):
        return len(self.row)

    def add(self, key: str, vec: np.ndarray):
        n = len(self.keys)
        if n == len(self.m):
            bigger = np.empty((2 * n, self.m.shape[1]), dtype=np.float32)
            bigger[:n] = self.m[:n]
            self.m = bigger
        self.m[n] = vec
        self.keys.append(key)
        self.row[key] = n

    def remove(self, key: str):
        i = self.row.pop(key, None)
        if i is None:
            return
        self.m[i] = 0.0
        self.keys[i] = None
        self.dead += 1
        if self.dead * 2 > len(self.keys):
            live = [i for i, k in enumerate(self.keys) if k is not None]
            m = np.empty((max(16, 2 * len(live)), self.m.shape[1]), dtype=np.float32)
            m[:len(live)] = self.m[live]
            self.m, self.keys, self.dead = m, [self.keys[i] for i in live], 0
            self.row = {k: i for i, k in enumerate(self.keys)}

    def view(self) -> tuple[np.ndarray, list[str | None]]:
        n = len(self.keys)
        return self.m[:n], self.keys[:n]


class MemoryStore:
    """One process, no persistence. Holds at most max_entries answers; the oldest go first: oldest by when they were
    written, not by when they arrived here, which for an imported answer is later."""

    def __init__(self, ttl: float, max_entries: int, clock=time.time):
        self.ttl, self.max_entries, self.clock = ttl, max_entries, clock
        self.entries: dict[str, Entry] = {}
        self.vectors: dict[str, np.ndarray] = {}
        self.scopes: dict[str, _Rows] = {}
        # A heap of (created, number of the put, exact key). An item whose number is not in puts any more belongs to
        # an answer that was removed or replaced; it is passed over when it comes to the top.
        self.ages: list[tuple[float, int, str]] = []
        self.puts: dict[str, int] = {}
        self.count = itertools.count()

    def _oldest(self) -> str | None:
        while self.ages and self.puts.get(self.ages[0][2]) != self.ages[0][1]:
            heapq.heappop(self.ages)
        return self.ages[0][2] if self.ages else None

    def _live(self, e: Entry | None) -> bool:
        return e is not None and self.clock() - e.created < self.ttl

    def _drop(self, exact: str):
        e = self.entries.pop(exact, None)
        self.vectors.pop(exact, None)
        self.puts.pop(exact, None)
        rows = self.scopes.get(e.scope) if e is not None else None
        if rows is not None:
            rows.remove(exact)
            if not len(rows):
                del self.scopes[e.scope]

    async def get(self, exact: str) -> Entry | None:
        e = self.entries.get(exact)
        if e is not None and not self._live(e):
            self._drop(exact)
            return None
        return e

    async def search(self, scope: str, vec: np.ndarray) -> tuple[Entry, float] | None:
        rows = self.scopes.get(scope)
        if rows is None or not len(rows):
            return None
        m, keys = rows.view()   # a put while the worker thread runs appends past these rows, never under them
        # A big scope is a matrix-vector product over every entry: CPU work that would stall every other request
        # on the event loop, so past a few thousand rows it runs on a worker thread.
        sims = await asyncio.to_thread(np.dot, m, vec) if len(keys) > 2000 else m @ vec
        for i in np.argsort(-sims):
            if keys[i] is None:
                continue
            e = self.entries.get(keys[i])
            if self._live(e):
                return e, float(sims[i])
        return None

    async def put(self, key: CacheKey, vec: np.ndarray | None, response: dict, created: float | None = None,
                  keep_fresher: bool = False) -> bool:
        """Store an answer. Without a vector (a question too long to embed safely) it can only be an exact hit.
        created, for an imported answer, keeps its age, so it expires when it would have. With keep_fresher a live
        answer written after created stays, and the reply is False."""
        created = self.clock() if created is None else created
        held = self.entries.get(key.exact)
        if keep_fresher and self._live(held) and held.created > created:
            return False
        if held is not None:
            self._drop(key.exact)
        self.entries[key.exact] = Entry(key.space, key.question, response, created, key.model, key.partition)
        self.puts[key.exact] = n = next(self.count)
        heapq.heappush(self.ages, (created, n, key.exact))
        if len(self.ages) > 2 * len(self.entries) + 64:   # mostly answers since replaced
            self.ages = [(e.created, self.puts[k], k) for k, e in self.entries.items()]
            heapq.heapify(self.ages)
        if vec is not None:
            v = vec.astype(np.float32)
            self.vectors[key.exact] = v
            rows = self.scopes.get(key.space)
            if rows is None:
                rows = self.scopes[key.space] = _Rows(len(v))
            rows.add(key.exact, v)
        self._expire()
        while len(self.entries) > self.max_entries:
            self._drop(self._oldest())
        return True

    def _expire(self):
        """Let go of expired answers from the oldest end, so one is not held, vector and all, until it is asked for
        again or SEMCACHE_MAX_ENTRIES pushes it out."""
        while (k := self._oldest()) is not None and not self._live(self.entries[k]):
            self._drop(k)

    async def size(self) -> int:
        """Answers held and still live."""
        self._expire()
        return len(self.entries)

    async def dim(self, scope: str) -> int | None:
        """The length of the vectors searched in a scope, None while it holds none."""
        rows = self.scopes.get(scope)
        return rows.m.shape[1] if rows is not None else None

    async def items(self):
        """Every live answer as (exact key, entry, vector or None), oldest first."""
        for k, e in sorted(self.entries.items(), key=lambda item: item[1].created):
            if self._live(e):
                yield k, e, self.vectors.get(k)

    async def delete(self, model: str | None = None, partition: str | None = None) -> int:
        """Remove the answers for a model, a partition, both, or (neither given) every answer. Returns how many."""
        doomed = [k for k, e in self.entries.items()
                  if (model is None or e.model == model) and (partition is None or e.partition == partition)]
        for k in doomed:
            self._drop(k)
        return len(doomed)

    async def ping(self):
        pass

    async def aclose(self):
        pass


class RedisStore:
    """Shared by every replica. Answers are strings with a TTL; each scope's questions are a Redis 8 vector set.

    Vector sets have no per-element TTL, so an element whose answer has expired is removed when a search finds it,
    and the whole set expires once its scope sees no new answers for ttl seconds. Vectors are stored unquantised
    (NOQUANT) so the similarity compared against the threshold is the exact cosine.
    """

    def __init__(self, client, ttl: int, prefix: str = "semcache", clock=time.time):
        self.r, self.ttl, self.prefix, self.clock = client, int(ttl), prefix, clock

    def _ek(self, exact: str) -> str:
        return f"{self.prefix}:e:{exact}"

    def _vk(self, scope: str) -> str:
        return f"{self.prefix}:v:{scope}"

    @staticmethod
    def _entry(raw) -> Entry | None:
        if raw is None:
            return None
        d = json.loads(raw)
        return Entry(d["scope"], d["question"], d["response"], d["created"], d.get("model", ""),
                     d.get("partition", ""))   # entries written before 0.3.0 have neither

    def _live(self, e: Entry | None) -> bool:
        """Redis drops an answer after the TTL it was written with, which may be longer than the one in force now."""
        return e is not None and self.clock() - e.created < self.ttl

    async def get(self, exact: str) -> Entry | None:
        e = self._entry(await self.r.get(self._ek(exact)))
        return e if self._live(e) else None

    SEARCH_COUNT, SEARCH_ROUNDS = 5, 8

    async def search(self, scope: str, vec: np.ndarray) -> tuple[Entry, float] | None:
        """The closest live answer. An answer's string expires but its vector stays, so the closest few can all be
        dead: they are removed and the search runs again (a few rounds at most), instead of reporting no answer
        while a live one sits just behind them."""
        blob = vec.astype(np.float32).tobytes()
        for _ in range(self.SEARCH_ROUNDS):
            try:
                res = await self.r.execute_command("VSIM", self._vk(scope), "FP32", blob, "WITHSCORES", "COUNT",
                                                   self.SEARCH_COUNT)
            except Exception as e:  # the set does not exist yet
                if "key does not exist" in str(e).lower() or "no such key" in str(e).lower():
                    return None
                raise
            if not res:
                return None
            pairs = list(res.items() if isinstance(res, dict) else zip(res[::2], res[1::2], strict=True))
            for elem, score in pairs:
                elem = elem.decode() if isinstance(elem, bytes) else elem
                e = await self.get(elem)
                if e is None:
                    await self.r.execute_command("VREM", self._vk(scope), elem)
                    continue
                return e, 2.0 * float(score) - 1.0  # VSIM scores are (1 + cosine) / 2
            if len(pairs) < self.SEARCH_COUNT:
                return None                         # every vector in the set was dead
        return None

    async def put(self, key: CacheKey, vec: np.ndarray | None, response: dict, created: float | None = None,
                  keep_fresher: bool = False) -> bool:
        """As MemoryStore.put. With keep_fresher the look and the write are one step: an answer another request, or
        another replica, stores in between makes Redis refuse the write, and the look is taken again."""
        now = self.clock()
        created = now if created is None else created
        ttl = max(1, int(self.ttl - (now - created)))   # an imported answer keeps the time it had left
        doc = json.dumps({"scope": key.space, "question": key.question, "response": response, "created": created,
                          "model": key.model, "partition": key.partition})
        ek, vk = self._ek(key.exact), self._vk(key.space)

        def write(p):
            p.set(ek, doc, ex=ttl)
            if vec is not None:
                p.execute_command("VADD", vk, "FP32", vec.astype(np.float32).tobytes(), key.exact, "NOQUANT")
                p.expire(vk, self.ttl)

        async def write_unless_fresher(p) -> bool:
            held = self._entry(await p.get(ek))
            p.multi()
            if self._live(held) and held.created > created:
                return False
            write(p)
            return True

        if keep_fresher:
            return await self.r.transaction(write_unless_fresher, ek, value_from_callable=True)
        async with self.r.pipeline(transaction=True) as p:
            write(p)
            await p.execute()
        return True

    async def delete(self, model: str | None = None, partition: str | None = None) -> int:
        """Remove the answers for a model, a partition, both, or (neither given) every answer. Returns how many.

        Every answer is read to check it, a batch of keys at a time, so this is an operator's tool, not something
        to call per request. A removed answer's vector goes from its scope's set too."""
        removed = 0
        batch = []
        async for k in self.r.scan_iter(match=f"{self.prefix}:e:*", count=500):
            batch.append(k)
            if len(batch) >= 500:
                removed += await self._delete_batch(batch, model, partition)
                batch = []
        if batch:
            removed += await self._delete_batch(batch, model, partition)
        if model is None and partition is None:
            async for k in self.r.scan_iter(match=f"{self.prefix}:v:*", count=500):
                await self.r.unlink(k)
        return removed

    async def _delete_batch(self, keys, model, partition) -> int:
        docs = await self.r.mget(keys)
        queued = 0
        async with self.r.pipeline(transaction=False) as p:
            for k, raw in zip(keys, docs, strict=True):
                if raw is None:
                    continue
                e = self._entry(raw)
                if (model is not None and e.model != model) or (partition is not None and e.partition != partition):
                    continue
                k = k.decode() if isinstance(k, bytes) else k
                p.unlink(k)
                p.execute_command("VREM", self._vk(e.scope), k[len(self.prefix) + 3:])
                queued += 1
            replies = await p.execute(raise_on_error=False) if queued else []
        # Two replies an answer, UNLINK's then VREM's. UNLINK's is how many keys went: 0 for an answer that expired
        # in between, or the error of a Redis that refused, which must not read as a tenant's data erased. A VREM
        # that fails leaves a vector without an answer, as an expiry does: the next search removes it.
        removed = 0
        for reply in replies[::2]:
            if isinstance(reply, Exception):
                raise reply
            removed += int(reply)
        return removed

    async def items(self):
        """Every live answer as (exact key, entry, vector or None), read a batch of keys at a time."""
        batch = []
        async for k in self.r.scan_iter(match=f"{self.prefix}:e:*", count=500):
            batch.append(k)
            if len(batch) >= 500:
                async for item in self._items(batch):
                    yield item
                batch = []
        async for item in self._items(batch):
            yield item

    async def _items(self, keys):
        if not keys:
            return
        for k, raw in zip(keys, await self.r.mget(keys), strict=True):
            e = self._entry(raw)
            if not self._live(e):
                continue
            exact = (k.decode() if isinstance(k, bytes) else k)[len(self.prefix) + 3:]
            try:
                emb = await self.r.execute_command("VEMB", self._vk(e.scope), exact)
            except Exception as err:  # no set: it expired or never was, and the answer can only be an exact hit
                if "key does not exist" not in str(err).lower() and "no such key" not in str(err).lower():
                    raise                 # a timeout, say: the answer has a vector, and must not go out without it
                emb = None
            vec = np.asarray([float(x) for x in emb], dtype=np.float32) if emb else None
            yield exact, e, vec

    async def dim(self, scope: str) -> int | None:
        try:
            return int(await self.r.execute_command("VDIM", self._vk(scope)))
        except Exception as e:  # the set does not exist yet
            if "key does not exist" in str(e).lower():
                return None
            raise

    async def size(self) -> int:
        n = 0
        async for _ in self.r.scan_iter(match=f"{self.prefix}:e:*", count=1000):
            n += 1
        return n

    async def ping(self):
        await self.r.ping()

    async def aclose(self):
        await self.r.aclose()
