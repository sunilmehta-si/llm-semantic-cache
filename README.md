# llm-semantic-cache

A cache in front of an OpenAI-compatible LLM server (vLLM, llm-d, Ollama, a gateway) that answers a repeated
question from memory instead of the GPU, including when it is asked in different words.

```
client ──> semcache ──exact or close-enough match──> stored answer          (no GPU)
              │
              └─ miss ──> single-flight ──> breaker ──> primary model
                                               └──────> fallback model
```

## How a request is answered

1. **Bypass.** Tool calls, `n > 1`, `temperature` above `SEMCACHE_MAX_TEMPERATURE` (default 0, and
   a request without `temperature`, or with `null`, counts as OpenAI's default of 1; one that is not a number is
   `x-semcache-bypass: invalid-temperature`), and `Cache-Control: no-cache` go straight to the model. These answers are not repeatable, so serving a stored one would be wrong.
2. **Exact match.** Same scope, same question after lower-casing and collapsing whitespace. No embedding call.
   A question sent as a list of text parts is the same question as the string; one with an image, audio or a
   file in it is not cached (`x-semcache-bypass: non-text-content`).
3. **Semantic match.** The question is embedded (any `POST /v1/embeddings` server) and compared, by cosine
   similarity, with the questions stored **in the same scope**. At or above `SEMCACHE_THRESHOLD` the stored answer
   is returned with `x-semcache: semantic` and `x-semcache-similarity`, unless the guard (`SEMCACHE_GUARD`, off by
   default; see [The guard](#the-guard)) finds the two questions differ in a number or a negation: then it is a miss.
   A question longer than `SEMCACHE_MAX_SEMANTIC_CHARS` (2,000) is matched exactly only: embedding models read
   a few hundred tokens and many servers cut the rest off silently, so two long questions that start with the
   same pasted text would get one vector and each other's answers (`semcache_long_questions_total`).
4. **Miss.** The request goes to the model. A complete answer (`finish_reason: stop`, no tool calls) is stored; an
   error or a cut-off answer is not.

A client that needs a fresh answer sends `Cache-Control: max-age=N`: stored answers older than `N` seconds are
not served (`semcache_max_age_refused_total`), and the answer the model then gives replaces the old one. With
`max-age=0` the request always reaches the model, and its answer is stored for the next; `no-cache` neither
looks nor stores.

**Scope** is everything except the text of the last user message: that message's `name`, model, system prompt, earlier turns, `max_tokens`,
sampling settings, `response_format`, `stop`, and any field a server adds (vLLM's `top_k` or
`chat_template_kwargs`, OpenAI's `reasoning_effort`). Only fields that cannot change the answer are left out:
`stream`, `user`, `metadata`, `stream_options`, `n: 1`, `service_tier`, `store`, `prompt_cache_key`, and `seed` when
`temperature` is 0; a whole number is the same setting with or without a point (`temperature: 0.0`).
Only the last user message is compared by meaning. So "What is
the refund window?" under one shop's system prompt never gets the answer written for another shop, and the
same question after a different conversation is a different question.

Every response says what happened: `x-semcache: exact | semantic | miss | bypass`, plus `x-semcache-bypass`
(the reason), `x-semcache-upstream` (`primary` or `fallback`) and `x-semcache-shared` (see below).

## Streaming

`stream: true` requests are cached like any other; streaming and plain requests share answers.
A request whose `stream_options` is not an object is a bypass (`x-semcache-bypass: invalid-stream-options`): the model
server is left to refuse it.

- **Hit.** The stored answer is sent as OpenAI chunk events, about a word per event, then `data: [DONE]`, with a
  usage event when `stream_options.include_usage` asks for one.
- **Miss.** The model's stream is passed on as it is written (the first token is not held back for the rest)
  and read on the way through; when it ends with `[DONE]` and `finish_reason: stop`, the answer is stored. A
  stream that breaks, ends early or is cut off by `max_tokens` is not stored.
- **Until the model server answers 200** a streamed request gets the breakers and the fallback like any other;
  after it there is nothing to fall back to, and a broken stream is cut off for the client too
  (`semcache_upstream_requests_total{outcome="stream-broken"}`).
- **Usage.** semcache asks the model for usage on a streamed miss, so the stored answer records the tokens it
  saves, and removes that event from the stream of a client that did not ask for it
  (`SEMCACHE_STREAM_USAGE=false` for a server that refuses `stream_options`).
- **Not shared.** Identical streamed misses each go to the model: single-flight would hold back their first
  token until another request's answer had finished.

## Who can use it

A cache answers without the model, and without whatever checks keys in front of the model, so it needs its own
key check. Set `SEMCACHE_API_KEYS_FILE` to a file of `name:key` lines:

```
# one line per client
shop-a:sk-a-3f9c...
shop-b:sk-b-81d2...
```

Then a chat request without `Authorization: Bearer` and one of those keys gets `401` (`invalid_api_key`) before
the cache is looked at. Only SHA-256 digests of the keys are kept in memory. The file is re-read when it
changes (checked at most every 10 seconds), so a rotated Kubernetes Secret takes effect without a restart; a
change that does not parse keeps the keys already loaded (`semcache_api_keys_reloads_total{outcome="error"}`). `/healthz`, `/readyz` and
`/metrics` stay open for probes and scrapers. Without the file, anyone who can reach the proxy can use it.

By default every caller shares one cache: right for one application in front of one model, wrong for tenants
whose answers must stay their own. `SEMCACHE_PARTITION` keeps them apart:

| `SEMCACHE_PARTITION` | Answers shared between |
|---|---|
| empty (default) | every caller |
| `caller` | requests with the same key's name (needs `SEMCACHE_API_KEYS_FILE`) |
| `header:X-Tenant` | requests with the same value of that header; a request without it is not cached (`x-semcache-bypass: no-partition`). Not `Authorization`, `Cookie` or another credential header: the value is stored with every answer, so semcache refuses to start; use `caller` |

The partition is part of the scope, so a tenant's answer is never a hit, exact or semantic, for another tenant.
With `header:NAME` that holds only if the header cannot be chosen by the client: semcache takes its value as
given, so a client that sends another tenant's `X-Tenant` is served that tenant's answers. Use it behind a
gateway that sets the header from its own authentication and overwrites what the client sent; otherwise use
`caller`, which comes from the client's key.

## What keeps it safe under load

- **Single-flight.** 50 identical requests that miss at the same time make **one** model call; the other 49 wait
  for it (`semcache_singleflight_shared_total`). The call runs as its own task, so a client that disconnects
  does not cancel the answer the others are waiting for. A failure is shared the same way, and the next request
  tries again.
- **Circuit breaker per upstream.** After `SEMCACHE_BREAKER_FAILURES` consecutive failures (connection errors,
  timeouts, 429, 5xx, a stream that breaks or times out before its first piece) the upstream is skipped
  for `SEMCACHE_BREAKER_RESET_SECONDS`, then one trial request decides whether it is back;
  a trial whose client hung up before the answer is given up after another reset period. A 400 is the request's
  fault and is returned as is, not retried.
- **Fallback.** With `SEMCACHE_FALLBACK_URL` set, a failed or skipped primary is followed by the fallback, with
  the model renamed to `SEMCACHE_FALLBACK_MODEL` if set. A stream that breaks before its first piece falls back
  too, so the response headers of a primary's stream are sent with its first piece. An answer from another model than the request names is
  passed on but not stored: it would be served as the request's model's own after the outage. With every breaker
  open the answer is `503` with `Retry-After`.
- **Fail open.** If the embedding server is down, requests go to the model as if the cache were not there
  (`x-semcache-bypass: embed-error`). The same holds for the store: with Redis unreachable a request is answered
  by the model (`x-semcache-bypass: store-error`, `semcache_store_errors_total{op}`), and an answer that cannot
  be written is still returned. `/readyz` reports the store as down so the outage is visible; the Kubernetes
  readiness probe is on `/healthz`, so a Redis outage does not take every replica out of the Service.
- **Bounded request bodies.** A body over `SEMCACHE_MAX_BODY_BYTES` (4 MiB) is refused with `413` before it is
  parsed; a declared length is checked before reading, a chunked body is read only up to the limit.
- **One embedding per question.** The vectors of the last `SEMCACHE_EMBED_CACHE_SIZE` (10,000) questions are
  kept, so a question that misses again (under another system prompt, for another tenant, after an answer that
  could not be stored) is not sent to the embedding server again, and identical questions that miss at the same
  time share one embedding call. A failed embedding is not remembered.
- **No event-loop stalls.** In the memory store, searching a scope with more than 2,000 entries runs on a worker
  thread, so one big similarity search does not hold up every other request.

## Stores

| `SEMCACHE_STORE` | Where | Shared by replicas | Eviction |
|---|---|---|---|
| `memory` (default) | the process | no | TTL, then oldest first past `SEMCACHE_MAX_ENTRIES` |
| `redis` | Redis 8: one string per answer, one [vector set](https://redis.io/docs/latest/develop/data-types/vector-sets/) per scope | yes | TTL on answers; a vector whose answer expired is removed when a search finds it, and an idle scope's set expires |

Vectors are stored unquantised in Redis (`NOQUANT`), so the number compared with the threshold is the exact
cosine. The tests run against both stores, with a real Redis 8 in CI.

## Run it

```bash
pip install .
SEMCACHE_UPSTREAM_URL=http://localhost:8000 SEMCACHE_EMBED_URL=http://localhost:11434 \
SEMCACHE_EMBED_MODEL=all-minilm semcache --host 0.0.0.0 --port 8080
```

`semcache config` prints the settings in force (secrets only as `(set)`), checks the API keys file, warns about
`SEMCACHE_*` variables that are not settings, and exits 1 on anything that would stop start-up:
`kubectl exec deploy/semcache -- semcache config`.

A server that wants a key gets one from `SEMCACHE_UPSTREAM_API_KEY`, `SEMCACHE_FALLBACK_API_KEY` or
`SEMCACHE_EMBED_API_KEY`, sent as `Authorization: Bearer`; the keys are kept out of the settings' printed form.
The client's own `Authorization` and cookies never reach the model; its `x-request-id`, `traceparent` and
`tracestate` do (`SEMCACHE_FORWARD_HEADERS`), so a trace continues through the model server. Listing a
credential header there stops start-up. So does a key for a server whose URL names a user (`http://user:password@...`):
only one of the two can be sent.

Point any OpenAI client at `http://localhost:8080/v1`. Every setting is a `SEMCACHE_*` environment variable;
see [Configuration](#configuration). `/healthz`, `/readyz` (checks the store) and `/metrics`.

## Run it on Kubernetes

Each tagged release pushes a linux/amd64 and linux/arm64 image to `ghcr.io/sunilmehta-si/llm-semantic-cache`,
with a provenance attestation (`gh attestation verify oci://ghcr.io/sunilmehta-si/llm-semantic-cache:<tag>
--repo sunilmehta-si/llm-semantic-cache`). [deploy/](deploy/) holds:

- `semcache.yaml`: two replicas sharing Redis, settings in a ConfigMap, the admin token and API keys from a
  Secret mounted as a directory (so a rotated key reaches the pod: the kubelet updates the file within about a
  minute, and semcache re-reads it), probes on `/healthz` (not the store: see Fail open), a 5 s preStop and a 25 s drain for
  streams in flight, a PodDisruptionBudget, and a non-root, read-only, capability-free pod.
- `redis.yaml`: a single Redis 8 without persistence or a password, for trying it out, with a NetworkPolicy that
  lets only semcache's pods connect (the kind test checks another pod cannot).
- `alerts.yaml`: Prometheus alerts (every upstream down, a breaker open, embedding or Redis failures, an
  unreadable keys file, breaking streams, two versions running for 30 minutes), unit-tested with `promtool` in `alerts.test.yaml`.
- `grafana-dashboard.json`: hit rate, tokens saved, lookup and embedding latency, where questions land against the
  threshold, upstream outcomes, and what was refused or kept out, per namespace. Import it in Grafana and pick the
  Prometheus data source; it is generated by `hack/make_dashboard.py`, and a test checks every query names a metric
  and label semcache exports.
- `monitoring.yaml`: for the Prometheus Operator and Grafana's dashboard sidecar (kube-prometheus-stack), the same
  alerts as a PrometheusRule, a ServiceMonitor for the Service, and the dashboard as a ConfigMap. Generated from
  the two files above by `hack/make_monitoring.py`; your Prometheus may need its `release` label added.

```bash
kubectl create secret generic semcache --from-literal=admin-token="$(openssl rand -hex 32)" \
  --from-file=api-keys=./api-keys
kubectl apply -f deploy/redis.yaml -f deploy/semcache.yaml
```

CI applies these files unchanged (but for the image, built from the commit) to a kind cluster with a stub
model server, runs the end-to-end checks against both pods, and rotates a key while they run
([hack/e2e-kind.sh](hack/e2e-kind.sh)).

## Configuration

Every setting is an environment variable. `semcache config` prints the ones in force.

**Model servers**

| Variable | Default | |
|---|---|---|
| `SEMCACHE_UPSTREAM_URL` | `http://localhost:8000` | the OpenAI-compatible model server: vLLM, llm-d, Ollama, a gateway; without `/v1`, which semcache adds, and without a query (`?...`) |
| `SEMCACHE_UPSTREAM_API_KEY` | (none) | bearer token sent to it |
| `SEMCACHE_FALLBACK_URL` | (empty) | a second server, tried when the first fails or its breaker is open |
| `SEMCACHE_FALLBACK_MODEL` | (empty) | model name sent to the fallback; empty keeps the request's |
| `SEMCACHE_FALLBACK_API_KEY` | (none) | bearer token sent to the fallback |
| `SEMCACHE_UPSTREAM_TIMEOUT` | `120.0` | seconds to wait for a model server |
| `SEMCACHE_BREAKER_FAILURES` | `5` | consecutive failures that open a breaker |
| `SEMCACHE_BREAKER_RESET_SECONDS` | `30.0` | how long an open breaker skips its server before one trial request |
| `SEMCACHE_FORWARD_HEADERS` | `x-request-id,traceparent,tracestate` | client headers passed on to the model (never credentials, nor headers semcache writes itself: `Content-Length`, `Host`, `Accept-Encoding`, ...) |
| `SEMCACHE_STREAM_USAGE` | `true` | ask for usage on streamed misses, so saved tokens are counted |

**Matching**

| Variable | Default | |
|---|---|---|
| `SEMCACHE_EMBED_URL` | `http://localhost:8001` | serves `POST /v1/embeddings` |
| `SEMCACHE_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | the embedding model; changing it starts semantic matching afresh |
| `SEMCACHE_EMBED_API_KEY` | (none) | bearer token sent to the embedding server |
| `SEMCACHE_EMBED_TIMEOUT` | `2.0` | seconds to wait for an embedding; past it the request skips the cache |
| `SEMCACHE_EMBED_CACHE_SIZE` | `10000` | vectors of recent questions kept in memory; 0 turns it off |
| `SEMCACHE_THRESHOLD` | `0.95` | cosine similarity at or above which a stored answer is served |
| `SEMCACHE_GUARD` | (empty) | word checks a semantic hit must also pass: `numbers`, `negation` |
| `SEMCACHE_MAX_SEMANTIC_CHARS` | `2000` | longer questions are matched exactly only |
| `SEMCACHE_MAX_TEMPERATURE` | `0.0` | requests sampled hotter than this are not cached |

**Store**

| Variable | Default | |
|---|---|---|
| `SEMCACHE_STORE` | `memory` | `memory` or `redis` |
| `SEMCACHE_TTL_SECONDS` | `3600` | how long an answer is served |
| `SEMCACHE_MAX_ENTRIES` | `50000` | memory store only: past it the oldest answers go first |
| `SEMCACHE_REDIS_URL` | `redis://localhost:6379/0` | the Redis 8 to use |
| `SEMCACHE_REDIS_PASSWORD` | (none) | its password, kept out of the URL (set in both, semcache refuses to start) |
| `SEMCACHE_REDIS_TIMEOUT` | `0.5` | seconds per Redis call; past it the request skips the cache |

**Access**

| Variable | Default | |
|---|---|---|
| `SEMCACHE_API_KEYS_FILE` | (empty) | `name:key` lines; when set, clients must send one of the keys |
| `SEMCACHE_PARTITION` | (empty) | whose answers may be shared: empty (everyone), `caller`, or `header:NAME` |
| `SEMCACHE_ADMIN_TOKEN` | (none) | turns on `/admin`, and is the bearer token it needs |
| `SEMCACHE_MAX_BODY_BYTES` | `4194304` | larger request bodies are refused with 413 |
| `SEMCACHE_ACCESS_LOG` | `false` | one JSON line per chat request on the `semcache.access` logger |

## Access log

With `SEMCACHE_ACCESS_LOG=true`, every chat request writes one JSON line to the `semcache.access` logger: status,
result, bypass reason, similarity, upstream, whether it was shared, the caller's key name, milliseconds (to the
headers, for a stream) and the client's `x-request-id`. Never the question, the answer or a key.

## Metrics

| Metric | What it tells you |
|---|---|
| `semcache_requests_total{result}` | hit rate: exact, semantic, miss, bypass |
| `semcache_bypass_total{reason}` | why requests skipped the cache |
| `semcache_guard_refused_total{check}` | semantic hits the guard refused, by the check that refused them |
| `semcache_best_similarity` | similarity of the closest stored question, hit or not: where to put the threshold |
| `semcache_stored_total`, `semcache_not_stored_total{reason}` | answers written, and answers kept out and why (`status`, `fallback-model`, `bad-json`, `finish-reason`, `tool-calls`, `stream-broken`, `incomplete-stream`, `store-error`) |
| `semcache_entries` | answers held (memory store; for Redis see `/admin/stats`) |
| `semcache_tokens_saved_total` | completion tokens served from the cache instead of generated |
| `semcache_singleflight_shared_total` | duplicate misses that did not reach the model |
| `semcache_upstream_requests_total{upstream,outcome}` | primary and fallback calls, errors, breaker skips |
| `semcache_upstream_streams_total{upstream}` | streamed answers the model started; with `outcome="stream-broken"` above, the share that broke off |
| `semcache_breaker_open{upstream}` | 1 from the moment a breaker opens until a trial request succeeds |
| `semcache_embed_cache_total{result}` | question vectors reused from memory (`hit`) or fetched from the embedding server |
| `semcache_embed_seconds`, `semcache_embed_errors_total{kind}` | embedding server latency, and failures by kind (`timeout`, `connect`, `status-503`, `bad-response`) |
| `semcache_lookup_seconds` | embedding + search time per cacheable request |
| `semcache_request_seconds{result}` | time from a chat request's arrival until its response starts (a stream's headers), by `exact`, `semantic`, `miss`, `bypass` or `rejected`: what a hit saves against a miss |
| `semcache_build_info{version}` | always 1; which semcache version each pod runs |
| `semcache_rejected_total{reason}` | requests refused before the cache or the model saw them: `unauthorized` (no or an unknown key), `too-large`, `bad-json` (not JSON, or not an object) |
| `semcache_api_keys_reloads_total{outcome}` | re-reads of the keys file after a change; `error` kept the old keys |
| `semcache_max_age_refused_total` | stored answers not served because they were older than the client's `max-age` |
| `semcache_long_questions_total` | questions too long to match by meaning, matched exactly only |
| `semcache_store_errors_total{op}` | store calls (get, search, put) that failed and were answered without the cache |

## Admin API

Off unless `SEMCACHE_ADMIN_TOKEN` is set; then every call needs `Authorization: Bearer` with that token (a client
API key is never accepted), and without it every `/admin` path is a 404. With Redis
unreachable a call that needs it answers `503` and says what failed.

| Call | What it does |
|---|---|
| `GET /admin/stats` | version, store, entries, generations in flight, each breaker's state, client keys in force, the embedding cache's fill, the settings that decide hits |
| `POST /admin/lookup` | a chat request's dry run: the result it would get, the closest stored question and its similarity, the guard check that refused it; no model call, not counted as a request (`?partition=` for a tenant, and needed with `SEMCACHE_PARTITION=caller`: the key's name) |
| `DELETE /admin/cache?model=NAME` | remove one model's answers, after a new version is deployed |
| `DELETE /admin/cache?partition=NAME` | remove one tenant's answers, when it leaves or asks for its data to be erased |
| `DELETE /admin/cache?all=true` | remove every answer (without a parameter, or with an empty one, the call is refused) |
| `GET /admin/export` | every live answer with its vector, as JSON lines: every tenant's questions and answers, so keep the file as safe as the cache |
| `POST /admin/import` | load an export: answers keep their age and expire when they would have; expired and malformed lines, and answers older than the one held for the same request, are counted and skipped |

To keep a memory store's answers across a rollout, or move them into Redis:

```bash
curl -s -H "Authorization: Bearer $TOKEN" old:8080/admin/export > answers.jsonl
curl -s -H "Authorization: Bearer $TOKEN" --data-binary @answers.jsonl new:8080/admin/import
```

```bash
curl -s -H "Authorization: Bearer $SEMCACHE_ADMIN_TOKEN" localhost:8080/admin/lookup \
  -d '{"model":"m","temperature":0,"messages":[{"role":"user","content":"How long does shipping take?"}]}'
```

## What it costs

`bench/overhead.py` sends 1,000 requests per path, one at a time, through semcache in front of
[hack/stub_server.py](hack/stub_server.py), which answers chat and embedding calls in well under a millisecond, so
these are semcache's own costs (Darwin arm64, Python 3.14.7, Redis 8 on the same machine; [results/](results/)):

| path | memory p50 | memory p99 | Redis p50 | Redis p99 |
|---|---:|---:|---:|---:|
| straight to the model server (no semcache) | 0.23 ms | 0.56 ms | 0.23 ms | 0.38 ms |
| bypass: through semcache, not cacheable | 0.90 ms | 1.27 ms | 0.90 ms | 1.36 ms |
| exact hit | 0.37 ms | 0.87 ms | 0.59 ms | 0.92 ms |
| semantic hit | 0.99 ms | 1.41 ms | 1.78 ms | 2.90 ms |
| semantic hit, 10,000 answers in the scope | 1.66 ms | 2.65 ms | 3.31 ms | 4.66 ms |
| miss: embed, search, model, store | 2.42 ms | 3.21 ms | 7.34 ms | 9.96 ms |

- **The hop is under a millisecond.** A bypass costs 0.67 ms more than going straight to the model server.
- **An exact hit is cheaper than the hop.** 0.37 ms: one store read, no embedding, no model.
- **A semantic hit costs about 1 ms in memory and 1.8 ms in Redis**, including a call to the stub embedding
  server (a real embedding model adds its own time), and more with more answers in the scope to search: 1.7 ms
  and 3.3 ms at 10,000.
- **A miss adds 2.4 ms (memory) to 7.3 ms (Redis) to the model's own time**, measured with the 10,000 answers in
  its scope: embedding, the search, and writing the answer.

## Choosing the threshold

A semantic cache's failure is quiet: it answers a different question with confidence. `bench/threshold.py`
measures that. It embeds question pairs labelled by people (same meaning or not) and reports, for thresholds
0.80 to 0.99, the share of paraphrases the cache would answer and the share of *different* questions it would
answer with the wrong stored answer.

```bash
python bench/fetch_pairs.py data/                      # QQP and PAWS as pairs.jsonl (needs pyarrow)
python -m bench.threshold --pairs data/qqp.jsonl --embed-url http://localhost:11434 --model all-minilm \
    --out results/all-minilm-qqp.json
```

### Results (2 models, 2 pair sets, through Ollama's `/v1/embeddings`)

Questions are sent as the cache sends them: raw text, no task prefix. Similarities are rounded to 4
decimals. Full sweeps, with every pair's similarity, in [results/](results/).

**Quora Question Pairs** (40,430 real question pairs, 36.8% labelled duplicates): what a cache sees.

| threshold | all-minilm: paraphrases hit | all-minilm: different questions hit | nomic-embed-text: paraphrases hit | nomic-embed-text: different questions hit |
|---:|---:|---:|---:|---:|
| 0.90 | 42.2% | 6.4% | 52.8% | 9.5% |
| 0.95 | 20.7% | 1.9% | 25.6% | 2.3% |
| 0.98 | 7.7% | 0.4% | 9.6% | 0.5% |

**PAWS** (8,000 pairs made of the same words, 44.2% same meaning): "flights from A to B" against "flights from
B to A".

| threshold | all-minilm: paraphrases hit | all-minilm: different meaning hit | nomic-embed-text: paraphrases hit | nomic-embed-text: different meaning hit |
|---:|---:|---:|---:|---:|
| 0.90 | 94.9% | 91.7% | 98.8% | 97.4% |
| 0.95 | 87.1% | 76.6% | 93.3% | 86.2% |
| 0.98 | 63.8% | 45.1% | 76.4% | 55.7% |

What this says:

- **There is no threshold that is both useful and safe.** On QQP at 0.95, all-minilm answers 1 paraphrase in 5
  from the cache, and 1.9% of genuinely different questions get someone else's answer. Of the pairs it would
  serve, 86.4% really were the same question, so about 1 cached answer in 7 is for a different question.
- **Embeddings barely see word order.** On PAWS the share of hits that are right stays within a few points of
  the 44% base rate at every threshold, for both models: a swapped "from" and "to" looks like the same question.
  A semantic cache is unsafe where order or a single word carries the answer (routes, who-did-what, negation)
  unless something checks the match.
- **The bigger model is not safer.** nomic-embed-text (274 MB) scores everything a little higher than
  all-minilm (46 MB): more paraphrases hit at a given threshold and more wrong questions too.

## The guard

An embedding hardly sees the one word that changes an answer. `SEMCACHE_GUARD` takes a comma-separated list of
word checks that a semantic hit must also pass; a hit that fails one goes to the model as a miss and counts in
`semcache_guard_refused_total{check}`. Exact hits are not checked.

- `numbers`: both questions hold the same numbers, each as often. "Tax brackets for 2024" never gets the answer for
  2025, "-40 degrees" never gets the answer for "40 degrees" (a hyphen inside a word, as in "covid-19", is not a
  minus), and "2 tablets 2 times a day" never gets the answer for "2 tablets a day". A number written as a word
  ("three days") is not read.
- `negation`: both questions negate, or neither does ("not", "no", "never", "without", "can't", ...). A curly
  apostrophe, as phone keyboards type it ("can’t"), reads the same as a straight one, and so do the accent and the
  backtick typed in its place ("can´t").

```bash
SEMCACHE_GUARD=numbers,negation semcache ...
```

`bench/guard.py` replays the threshold benchmark's pairs at 0.95 through the guard (the pairs files from
`bench/fetch_pairs.py`, the similarities from [results/](results/)):

```bash
python -m bench.guard --pairs data/qqp.jsonl --results results/all-minilm-qqp.json \
    --out results/guard-all-minilm-qqp.json
```

**Quora Question Pairs** at 0.95 ("right" is the share of served pairs that were the same question):

| checks | all-minilm: paraphrases hit | all-minilm: different questions hit | all-minilm: right | nomic-embed-text: paraphrases hit | nomic-embed-text: different questions hit | nomic-embed-text: right |
|---|---:|---:|---:|---:|---:|---:|
| none | 20.7% | 1.9% | 86.4% | 25.6% | 2.3% | 86.7% |
| `numbers` | 20.6% | 1.7% | 87.7% | 25.3% | 2.1% | 87.6% |
| `negation` | 20.6% | 1.9% | 86.6% | 25.4% | 2.2% | 86.9% |
| `numbers,negation` | 20.4% | 1.6% | 87.9% | 25.1% | 2.0% | 87.8% |
| same words, other order * | 20.4% | 1.8% | 86.6% | 25.3% | 2.2% | 86.9% |
| `numbers,negation` + order * | 20.1% | 1.6% | 88.2% | 24.8% | 2.0% | 88.0% |

**PAWS** at 0.95:

| checks | all-minilm: paraphrases hit | all-minilm: different meaning hit | all-minilm: right | nomic-embed-text: paraphrases hit | nomic-embed-text: different meaning hit | nomic-embed-text: right |
|---|---:|---:|---:|---:|---:|---:|
| none | 87.1% | 76.6% | 47.4% | 93.3% | 86.2% | 46.2% |
| `numbers` | 86.6% | 76.3% | 47.3% | 92.7% | 85.7% | 46.1% |
| `negation` | 87.0% | 76.5% | 47.4% | 93.3% | 86.1% | 46.2% |
| `numbers,negation` | 86.6% | 76.3% | 47.3% | 92.7% | 85.6% | 46.2% |
| same words, other order * | 80.8% | 64.6% | 49.8% | 86.9% | 74.4% | 48.1% |
| `numbers,negation` + order * | 80.3% | 64.3% | 49.7% | 86.3% | 73.9% | 48.1% |

\* not a guard check: measured here to see whether a word check can catch reordering.

These were measured with the checks of v0.3.1. Since then the guard also reads curly apostrophes, minus
signs, decimal commas ("1,5" is not "15"), a leading point (".5") and fractions written as one character ("½"),
and counts how often a number appears; the two benchmarks were not run again for that.

- **On real questions it helps a little and costs little.** `numbers,negation` refuses 1 in 7 (all-minilm) or 1
  in 9 (nomic-embed-text) of the hits for a different question, and under 2% of the paraphrase hits.
- **No word check fixes word order.** Refusing pairs made of the same words in another order takes out 14 to 16%
  of PAWS's wrong hits, but also about 7% of the right ones, and the share of served pairs that are right stays
  under 50%. Telling "from A to B" from "from B to A" needs a model that reads both questions together.

That is why the default threshold is 0.95, why the exact-match path runs first, why every hit is labelled with
its similarity, and why `semcache_best_similarity` is exported: the right threshold depends on the traffic.

## Tests

```bash
pip install -e '.[dev]' -c requirements-tested.txt
pytest                                                        # memory store
SEMCACHE_TEST_REDIS_URL=redis://localhost:6379/0 pytest      # and Redis 8
```

End to end, against the stub model server in `hack/` (no model or GPU needed):

```bash
REDIS_URL=redis://localhost:6379/15 hack/e2e-local.sh   # two replicas sharing Redis, over HTTP
hack/e2e-kind.sh                                        # the deploy/ manifests on a throwaway kind cluster
```

CI runs ruff, the tests against a Redis 8 service (a skipped Redis test fails the build), an OSV scan of the
pinned dependencies, promtool on the alerting rules, the HTTP end-to-end checks, and a Docker build. A second job
creates a kind cluster, applies `deploy/` as shipped, runs the same checks through the Service, and rotates a client
key while the pods run. Dependencies, actions and images are pinned and updated by Dependabot after a 14-day
cooldown.

## License

MIT
