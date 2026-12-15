"""End-to-end checks against a running semcache in front of hack/stub_server.py. Standard library only.

  python hack/e2e_checks.py SEMCACHE_URL STUB_URL [OTHER_REPLICA_URL]

Expects semcache started with SEMCACHE_PARTITION=caller, an API keys file holding shop-a:sk-e2e-a and
shop-b:sk-e2e-b, SEMCACHE_ADMIN_TOKEN=e2e-admin, and a fresh cache and stub. With a second replica's URL it also
checks that an answer stored through one replica is a hit on the other (the Redis store is shared).
"""
import json
import re
import sys
import urllib.error
import urllib.request

A, B, ADMIN = "sk-e2e-a", "sk-e2e-b", "e2e-admin"
Q = "How long do I have to return an item?"


def call(url, body=None, key=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"))
    req.add_header("content-type", "application/json")
    if key:
        req.add_header("authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def chat(base, question, key, **fields):
    body = {"model": "stub", "temperature": 0, "messages": [{"role": "user", "content": question}], **fields}
    return call(f"{base}/v1/chat/completions", body, key)


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else ': ' + str(detail)}")
    if not ok:
        check.failed += 1


check.failed = 0


def main(base, stub, other=None):
    status, _, _ = chat(base, Q, None)
    check("no key: 401", status == 401, status)
    status, h, body = chat(base, Q, A)
    check("first ask: miss", (status, h.get("x-semcache")) == (200, "miss"), (status, h))
    answer = json.loads(body)["choices"][0]["message"]["content"]
    check("the model's answer", answer == f"Answer to: {Q}", answer)
    status, h, body = chat(base, "  how long do I have to RETURN an item? ", A)
    check("same words, other case: exact", h.get("x-semcache") == "exact", h.get("x-semcache"))
    status, h, body = chat(base, "How long do I have to return an item??", A)
    check("same words, other punctuation: semantic", h.get("x-semcache") == "semantic", h.get("x-semcache"))
    status, h, body = chat(base, Q, A, stream=True)
    text = body.decode()
    check("streaming request: exact, replayed as events",
          h.get("x-semcache") == "exact" and text.rstrip().endswith("data: [DONE]") and "Answer " in text,
          (h.get("x-semcache"), text[-80:]))
    status, h, _ = chat(base, Q, B)
    check("another tenant, same question: miss", h.get("x-semcache") == "miss", h.get("x-semcache"))
    status, h, body = chat(base, "What is the warranty period?", B, stream=True)
    check("streamed miss passes through", h.get("x-semcache") == "miss" and b"[DONE]" in body, h.get("x-semcache"))
    status, h, _ = chat(base, "What is the warranty period?", B)
    check("streamed miss was stored", h.get("x-semcache") == "exact", h.get("x-semcache"))
    calls = json.loads(call(f"{stub}/calls")[2])
    check("the model was called 3 times", calls["chat"] == 3, calls)

    if other:
        status, h, _ = chat(other, Q, A)
        check("other replica: exact from the shared store", h.get("x-semcache") == "exact", h.get("x-semcache"))

    status, _, body = call(f"{base}/admin/stats", key=ADMIN)
    stats = json.loads(body) if status == 200 else {}
    check("admin stats: 3 answers in redis", (stats.get("store"), stats.get("entries")) == ("redis", 3), stats)
    status, _, body = call(f"{base}/admin/lookup?partition=shop-a", {"model": "stub", "temperature": 0, "messages": [
        {"role": "user", "content": "how long to return an item"}]}, ADMIN)
    look = json.loads(body) if status == 200 else {}
    check("admin lookup: a near miss and its closest question",
          look.get("result") == "miss" and look.get("closest", {}).get("question") == Q, look)
    status, _, body = call(f"{base}/admin/cache?partition=shop-b", key=ADMIN, method="DELETE")
    check("admin delete: shop-b's 2 answers", json.loads(body) == {"removed": 2}, body)
    status, h, _ = chat(base, Q, B)
    check("after delete: shop-b misses", h.get("x-semcache") == "miss", h.get("x-semcache"))
    status, h, _ = chat(base, Q, A)
    check("after delete: shop-a still hits", h.get("x-semcache") == "exact", h.get("x-semcache"))
    status, _, body = call(f"{base}/metrics")
    check("metrics", status == 200 and b'semcache_requests_total{result="semantic"}' in body)
    text = body.decode()
    version = re.search(r'^semcache_build_info\{version="([^"]+)"\} 1\.0$', text, re.M)
    check("metrics: the running version", version and version.group(1) == stats.get("version"),
          (version and version.group(1), stats.get("version")))
    counts = re.findall(r'^semcache_request_seconds_count\{result="(\w+)"\} (\S+)$', text, re.M)
    timed = {result: float(n) for result, n in counts}
    check("metrics: requests timed by result", timed.get("miss", 0) >= 1 and timed.get("exact", 0) >= 1, timed)
    print(f"{check.failed} failed")
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
