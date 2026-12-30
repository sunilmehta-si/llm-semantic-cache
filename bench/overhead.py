"""What semcache costs on each path, over real HTTP.

Sends requests one at a time (keep-alive) and reports the median and 99th percentile latency of:

  direct        straight to the model server, no semcache: the baseline
  bypass        through semcache, not cacheable (temperature 1): the proxy hop alone
  exact         an exact hit: one store read, no embedding, no model
  semantic      a semantic hit: an embedding call, a vector search, no model
  semantic-10k  the same with 10,000 other answers in the scope to search
  miss          a new question: embedding, search, the model, and the store write

The model and embedding server should be hack/stub_server.py, which answers in well under a millisecond, so the
numbers are semcache's own cost (plus one local hop to the stub for embeddings), not a model's.

usage: python -m bench.overhead --semcache http://127.0.0.1:18780 --model http://127.0.0.1:18790 \
           --admin-token TOKEN --store memory --out results/overhead-memory.json
"""
import argparse
import base64
import json
import platform
import statistics
import sys
import time

import httpx
import numpy as np

BASE_Q = "How long do I have to return an item"
WARMUP = 50
# Each semantic question is BASE_Q and one more mark than the last, and semcache compares a question over 2,000
# characters (SEMCACHE_MAX_SEMANTIC_CHARS) exactly only: past this many the "semantic" requests are misses.
MOST = 2000 - len(BASE_Q) - WARMUP - 1


def body(question: str, temperature: float = 0) -> dict:
    return {"model": "stub", "temperature": temperature, "messages": [{"role": "user", "content": question}]}


def timed(client: httpx.Client, url: str, payload: dict, expect: str | None) -> float:
    start = time.perf_counter()
    r = client.post(url, json=payload)
    took = time.perf_counter() - start
    r.raise_for_status()
    if expect is not None and r.headers.get("x-semcache") != expect:
        raise SystemExit(f"expected {expect}, got {r.headers.get('x-semcache')} for {payload['messages']}")
    return took * 1000


def new_question(i: int) -> str:
    """Four random words: far from every other question under any embedding, so each one is a miss."""
    rng = np.random.default_rng(1_000_000 + i)
    return " ".join(f"w{x:x}" for x in rng.integers(0, 2**40, size=4))


def summary(ms: list[float]) -> dict:
    s = sorted(ms)
    return {"n": len(s), "p50_ms": round(statistics.median(s), 3), "p99_ms": round(s[int(0.99 * (len(s) - 1))], 3)}


def fill(client: httpx.Client, base: str, token: str, n: int):
    """n more answers in the scope BASE_Q is stored in, with random vectors, through /admin/import."""
    rows = [json.loads(line) for line in client.get(f"{base}/admin/export",
                                                    headers={"authorization": f"Bearer {token}"}).text.splitlines()]
    seed = next(r for r in rows if r["question"] == BASE_Q + "?")
    dim = len(np.frombuffer(base64.b64decode(seed["vector"]), dtype=np.float32))
    rng = np.random.default_rng(0)
    lines = []
    for i in range(n):
        v = rng.standard_normal(dim).astype(np.float32)
        v /= np.linalg.norm(v)
        lines.append(json.dumps({**seed, "exact": f"{i:064x}", "question": f"filler {i}",
                                 "vector": base64.b64encode(v.tobytes()).decode()}))
    r = client.post(f"{base}/admin/import", content="\n".join(lines).encode(),
                    headers={"authorization": f"Bearer {token}"})
    r.raise_for_status()
    assert r.json()["imported"] == n, r.json()


def run(semcache: str, model: str, token: str, n: int, warmup: int = WARMUP) -> dict:
    chat = "/v1/chat/completions"
    out = {}
    with httpx.Client(timeout=30) as c:
        def measure(name, url, make, expect):
            for i in range(warmup):
                timed(c, url, make(n + i), expect)   # indexes the measured requests do not use
            out[name] = summary([timed(c, url, make(i), expect) for i in range(n)])

        measure("direct", model + chat, lambda i: body(f"direct {i}"), None)
        measure("bypass", semcache + chat, lambda i: body(f"bypass {i}", temperature=1), "bypass")
        timed(c, semcache + chat, body(BASE_Q + "?"), "miss")
        measure("exact", semcache + chat, lambda i: body(BASE_Q + "?"), "exact")
        # The same words, so the stub's bag-of-words vector is the same: a semantic hit with similarity 1. The
        # trailing marks make every question new text, so each one is embedded.
        measure("semantic", semcache + chat, lambda i: body(BASE_Q + "!" * (i + 2)), "semantic")
        fill(c, semcache, token, 10_000)
        measure("semantic-10k", semcache + chat, lambda i: body(BASE_Q + "." * (i + 2)), "semantic")
        measure("miss", semcache + chat, lambda i: body(new_question(i)), "miss")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--semcache", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--admin-token", required=True)
    p.add_argument("--store", required=True, help="the store semcache runs with, recorded in the output")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if not 1 <= a.n <= MOST:
        p.error(f"-n must be from 1 to {MOST}, got {a.n}")
    res = {"store": a.store, "requests_per_path": a.n, "machine": f"{platform.system()} {platform.machine()}",
           "python": platform.python_version(), "paths": run(a.semcache, a.model, a.admin_token, a.n)}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    json.dump(res["paths"], sys.stdout, indent=1)


if __name__ == "__main__":
    main()
