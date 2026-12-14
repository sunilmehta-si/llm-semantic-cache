# Changelog

## [0.3.0] - 2026-12-14

Streaming requests are cached, tenants can be kept apart, and semcache ships as an image with Kubernetes manifests
tested on a real cluster.

### Added

- **Streaming.** `stream: true` requests are looked up like any other. A hit is replayed as OpenAI chunk events. A
  miss is passed on as the model writes it, and stored once it ends with `[DONE]` and `finish_reason: stop`.
  semcache asks the model for usage on a streamed miss, and hides that event from a client that did not ask for it.
- **Client API keys** (`SEMCACHE_API_KEYS_FILE`, `name:key` lines). Only SHA-256 digests are held. The file is
  re-read when it changes, so a rotated Kubernetes Secret takes effect without a restart. A broken file keeps the
  keys already loaded.
- **Tenant partitions** (`SEMCACHE_PARTITION=caller` or `header:NAME`). A tenant's answers are never a hit for
  another tenant.
- **Admin API**, off unless `SEMCACHE_ADMIN_TOKEN` is set:
  - `GET /admin/stats`.
  - `POST /admin/lookup`, a dry run that returns the closest stored question and its similarity.
  - `DELETE /admin/cache` by model, by tenant, or every answer.
  - `GET /admin/export` and `POST /admin/import`, to carry a memory store across a rollout or move it into Redis.
- **`Cache-Control: max-age=N`.** Stored answers older than N seconds are not served, and the fresh answer
  replaces the old one.
- **Bearer tokens for the servers semcache calls**: `SEMCACHE_UPSTREAM_API_KEY`, `SEMCACHE_FALLBACK_API_KEY` and
  `SEMCACHE_EMBED_API_KEY`. `SEMCACHE_REDIS_PASSWORD` keeps the password out of the Redis URL.
- **Request ids and trace context go on to the model**: `x-request-id`, `traceparent` and `tracestate`. Client
  credentials never do.
- **Embedding cache.** The vectors of the last 10,000 questions are kept, so a repeat miss is not embedded again.
- **Access log** (`SEMCACHE_ACCESS_LOG=true`). Each chat request gets one JSON line, which never holds the
  question, the answer or a key.
- **New metrics:**
  - Embedding latency, and embedding failures by kind.
  - Store errors.
  - Rejected requests.
  - Key reloads.
  - `max-age` refusals.
  - Long questions.
  - Embedding cache hits.
- **`semcache config`** prints the settings in force (secrets as `(set)`), checks the keys file and warns about
  misspelt `SEMCACHE_*` variables. `semcache serve --graceful-timeout` sets how long requests in flight get to
  finish on shutdown.
- **Release workflow.** A pushed tag publishes a linux/amd64 and linux/arm64 image to
  `ghcr.io/sunilmehta-si/llm-semantic-cache`, with provenance attestations for the image and the wheel.
- **`deploy/`:**
  - Kubernetes manifests: two replicas, Redis, keys from a Secret, probes, a PodDisruptionBudget, a locked-down pod,
    and a preStop drain.
  - Prometheus alerts, unit-tested with promtool.
- **End-to-end tests.**
  - 17 checks over real HTTP against two replicas sharing Redis (in CI).
  - The same checks on a kind cluster with the manifests as shipped. That job also rotates a key while the pods
    run; the new key took effect within the kubelet's sync period (66 s and 96 s in two runs), with no restart.
- **`bench/overhead.py`** measures semcache's own cost per path; results are in the README.

### Fixed

- **A Redis outage returned 500s.** Store failures now fail open (`x-semcache-bypass: store-error`). Redis calls
  time out after `SEMCACHE_REDIS_TIMEOUT` (0.5 s), so a Redis that stops answering no longer holds requests
  forever.
- **Fields left out of the scope shared answers.** Fields the scope did not list were ignored: vLLM's
  `chat_template_kwargs`, `top_k`, `min_p` and `structured_outputs`, and OpenAI's `reasoning_effort` and
  `logprobs`. Two requests that differed only in one of them were served one answer. The scope now holds every
  field except those known not to change the answer.
- **Long questions could be served each other's answers.** Embedding servers truncate long input, so two long
  questions starting with the same pasted text had similarity 1.0. Past `SEMCACHE_MAX_SEMANTIC_CHARS` (2,000)
  questions are matched exactly only.
- **Changing `SEMCACHE_EMBED_MODEL` broke the Redis store** with a vector dimension mismatch. Vectors are now kept
  per embedding model.
- **Streamed bypasses were buffered**, so the first token arrived only when generation had finished.
- **Questions sent as a list of text parts were never cached.**
- **The memory store rebuilt a scope's matrix after every write.** With 10,000 answers in the scope, a miss's p50
  drops from 5.1 ms to 2.7 ms.
- **Kubernetes Service variables were reported as misspelt settings** (`SEMCACHE_PORT`,
  `SEMCACHE_REDIS_SERVICE_HOST`, ...). The manifests also turn them off.
- **Bad settings now stop start-up** with one line naming the variable, not a traceback. Request bodies over
  `SEMCACHE_MAX_BODY_BYTES` (4 MiB) are refused with 413.

## [0.2.0] - 2026-12-04

- `SEMCACHE_GUARD=numbers,negation`: a semantic hit whose question differs in a number or a negation is a miss.
  Measured on QQP and PAWS with `bench/guard.py`.

## [0.1.0] - 2026-12-03

- A semantic cache proxy for OpenAI-compatible chat completions:
  - Exact and meaning-based hits within a scope.
  - Single-flight.
  - A circuit breaker per upstream, and a fallback.
  - Memory and Redis 8 vector-set stores.
- The false-hit rate per threshold, measured on QQP and PAWS.
