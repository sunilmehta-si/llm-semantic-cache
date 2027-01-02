# Changelog

## Unreleased

On upgrade: a stored answer to a request that wrote a whole number with a point (`"temperature": 0.0`) is not found
again, so that request goes to the model once more. A model, fallback or embedding URL with a query (`?api-version=1`)
is refused at start-up.

Also refused at start-up: a key, admin token or client key that is not printable ASCII; a model, fallback or embedding
URL no client can call (`http://10.0.0.300`, port 0, a space in the host); an API key for a server whose URL names a
user; `SEMCACHE_REDIS_PASSWORD` beside a password in `SEMCACHE_REDIS_URL`; and a `SEMCACHE_PARTITION` header name no
request can carry (`header:X Tenant`). With `SEMCACHE_FALLBACK_MODEL` set, answers from the fallback are not stored.
Stored answers of a tenant whose header name is not ASCII are not found again. semcache no longer limits its
connections to the model.

### Fixed

- **An answer from a fallback that runs another model is not stored.** After an outage it was served as the main
  model's for up to the TTL. Counted as `semcache_not_stored_total{reason="fallback-model"}`.
- **A model that answers 200 and then hangs opens the circuit breaker.** The status alone counted as a success, so
  every streamed request waited for the whole timeout.
- **A hundred open streams no longer make a healthy model look down.** The next request waited for a free connection
  until the timeout, was a 502, and counted against the model.
- **Cookies from the model's gateway are not kept.** One set in answer to a caller went out with everyone's requests.
- **A streamed answer is stored even when the client hangs up at `[DONE]`**; the hang-up cancelled the write.
- **Two tenants could share one cache** when their names were not ASCII: `Voilà` and `VoilÅ` were read as one. And
  `DELETE /admin/cache?partition=Zürich` removed nothing and answered 200.
- **`semcache config` showed a Redis password given as `?password=`.**
- **An API key next to a URL with a user was never sent**, and nothing said so.
- **`temperature` 0.0 and 0 are one scope**, as are `top_p` 1.0 and 1: Python clients send the first and JavaScript
  clients the second, and the two never shared an answer.
- **A password in a model or embedding URL was logged with every call.** httpx logs each request at INFO with its URL,
  and `semcache serve` shows INFO. It is written `(set)`, as `semcache config` writes it.
- **The guard compares how often a number stands in a question**: "2 tablets 2 times a day" passed for "2 tablets a
  day". It reads `can´t` and ``can`t`` as the negation `can't` is.
- **The 503 with every breaker open carries `x-semcache`**, as every answer does. It was timed as `rejected` in
  `semcache_request_seconds` while the request counter had it as a miss or a bypass, and its access log line had no
  result.
- **A redirect from the model server is counted by its status**, not as `outcome="ok"`: ok is a 200, as for a stream.
- **A model, fallback or embedding URL with a query is refused at start-up.** `https://gateway/openai?api-version=1`
  was called as `/openai?api-version=1/v1/chat/completions`.
- `bench/guard.py` on pairs that all have one label reports a rate of 0; it divided by zero.
- **A stream that breaks before its first piece goes to the fallback.** The primary's 200 was passed on at once, so an
  engine that died or hung behind it cut the client off with the fallback standing by. With a fallback set, the
  response headers of the primary's stream are now sent with its first piece.
- **A stream that ends in `data: [DONE]` with no blank line after it is stored.** With a server that ends its streams
  so, no streamed answer was ever a hit.
- **`Retry-After` is the time until a model server is tried again**, rounded up and at least 1. It was the whole reset
  time, and 0 for one under a second.
- **The guard reads "Noël" as one word.** It was read as "no" and "l", which the negation check took for a "no".
- `bench/overhead.py` refuses a `-n` it cannot measure (over 1,913, or under 1) instead of stopping half way.
- **A shorter `SEMCACHE_TTL_SECONDS` holds for the answers Redis already has.** They were served for as long as the TTL
  they were written with.
- **A password in the Redis URL replaced `SEMCACHE_REDIS_PASSWORD`** without a word, so after a rotation the old one was
  sent. Setting both now stops the start.
- **The same vector is a hit at `SEMCACHE_THRESHOLD=1`.** About one in three missed by the rounding of 32-bit numbers.
- **A partition header name no request can carry is refused at start-up.** semcache ran as a proxy that never cached.
- **The guard tells `-$40` from `$40`**; the minus before a currency sign was dropped.
- **`/admin/import` does not replace a fresher answer with an older one.** A pod answers requests before its import
  runs. The older lines are counted in a new field of the response, `older`.
- **`/admin/lookup` with `SEMCACHE_PARTITION=caller` and no `?partition=` is a 400** that asks for the key's name. It
  said "miss" to questions the cache held an answer for.
- The numbers check read the names 百度 and 什么 as 100 and 10, and sent such questions to the model. 三天 and 五天
  (three and five days) are still told apart.
- Import, on Redis: a fresher answer stored while the import looks at the key stays. The look and the write were two
  steps; they are one transaction now.
- Export: an error while a vector is read from Redis cuts the export short. The answer was written without its vector,
  and after an import it was never found by meaning again.

## [0.4.0] - 2026-12-24

Security and correctness fixes since 0.3.1, each with a test that fails without it. Upgrade if requests carry a `name`
on the user message: one user could be served another's stored answer.

On upgrade: stored answers to questions with a `name` are not found again, so those questions go to the model once
more. Readiness in `deploy/semcache.yaml` is on `/healthz`. A model URL that ends in `/v1`, a URL without a host, and
`SEMCACHE_FORWARD_HEADERS` naming Content-Length, Host or Accept-Encoding are refused at start-up.

### Security

- **The `name` on the last user message is part of the scope.** Bob could be served Alice's stored answer to "What is
  my name?". Stored answers to questions with a `name` are not found again after the upgrade.
- **`DELETE /admin/cache?partition=` with an empty value** (an unset shell variable) emptied the whole cache; it is
  a 400. A Redis that refuses a delete is reported, where it read as a tenant's answers erased.

### Fixed

- **CI passed whatever the tests said**: `pytest | tee` ran without pipefail.
- **Each client that hung up on a stream could keep a connection to the model** with the access log on; after 100 the
  pool was empty and the next request got a 502.
- **Every 5xx from the model goes to the fallback and counts for the breaker**, 501, 524 and 529 too. Late failures no
  longer put off an open breaker's trial, and the model's Retry-After reaches the client.
- **`semcache_breaker_open` stays 1 until a trial request succeeds**; it fell to 0 after the reset time, so the alerts
  on it might never fire. Counters that alerts and the hit rate read start at 0, so the first event is seen.
- **Streams keep reasoning, refusals and logprobs** when stored or replayed. A stream or answer of a shape semcache does
  not know is passed on whole and not stored, where it was cut off or a 500.
- **Bodies that cannot be sent on** (1e999, half a surrogate pair, very deep nesting) are a 400, on `/admin/lookup` too,
  and odd `stream_options` or a huge temperature go to the model; all were a 500.
- **`Cache-Control` and forwarded headers sent on several lines** are read whole; only the first line counted.
- **The guard read "1,5" as 15, ".5" as 5 and "½ cup" as no number.**
- **The memory store evicts and expires by an answer's own age**, not by arrival, which an import turned round.
- **Settings**: URLs without a host or with a bad port are refused by name, a trailing newline in a token or key is
  dropped, and a keys file that is not UTF-8 is refused (a byte order mark is read past).
- **Admin API**: a store that is down is a 503 with the reason; an import refuses answers that could not be served.
- **The access log writes a line for a request that failed inside semcache**, with status 500.
- **A Redis outage took every replica out of the Service.** `deploy/semcache.yaml` probed readiness on `/readyz`,
  which fails while the store is down, though semcache answers without it. Readiness is now on `/healthz`.
- **A stream a gateway compressed reached the client as gzip bytes** with no Content-Encoding, and was never stored.
  Streams are now passed on decoded.
- **`SEMCACHE_FORWARD_HEADERS` took headers semcache writes itself**: a client's Content-Length was sent with
  semcache's body, Host named the client's host. Content-Length, Host, Accept-Encoding and the like are refused.
- **A number setting of `nan` or `inf` was accepted**: `SEMCACHE_MAX_TEMPERATURE=nan` cached sampled answers.
- **`semcache config` printed a password written into `SEMCACHE_REDIS_URL`**; so did the settings' repr.
- **A URL ending in `/v1`** (an OpenAI SDK base URL) sent every call to `/v1/v1/...`; it is refused at start-up.
- **Import**: an Infinity or NaN time was a 500 halfway or an answer never live; a time in the future kept an
  answer past the TTL; a question that was not text broke a later request's guard check with a 500.
- **The memory store held expired answers** until asked again or pushed out, and counted them in
  `semcache_entries` and `/admin/stats`.
- **`semcache_entries` read 0 on every pod with Redis**; it is no longer exported for a shared store.
- **A Redis search reported no answer when its closest five had expired**, though a live one sat behind them.
- **`semcache serve --port 70000`** ended in a traceback; a bad port or drain time is now one line.
- From the round before: the breaker's lost trial, a cut-off error body on a stream, bad temperatures, NaN in a
  body, the guard's curly apostrophes and minus signs, import vectors, credential partitions, fallback settings
  without a fallback, the Breaking-streams alert, and a NetworkPolicy for the trial Redis.

### Added

- **Identical questions that miss at the same time share one embedding call**, as they share one model call.
- The README says a `header:` partition protects tenants only behind a gateway that sets the header.

## [0.3.1] - 2026-12-15

Observability: a Grafana dashboard, and the metrics to see what a hit saves and which version is running.

### Added

- **`deploy/grafana-dashboard.json`**: hit rate, tokens saved, lookup and embedding latency, similarity of the
  closest stored question against the threshold, upstream outcomes, refusals and errors, and time until the
  response starts by result. It is generated by `hack/make_dashboard.py`; a test checks every query names a metric
  and label semcache exports, and promtool parses them.
- **`semcache_request_seconds{result}`**: time from a chat request's arrival until its response starts, by exact,
  semantic, miss, bypass or rejected.
- **`semcache_build_info{version}`**, and the version in `GET /admin/stats`.
- **`deploy/monitoring.yaml`**: a ServiceMonitor, the alerts as a PrometheusRule, and the dashboard as a ConfigMap
  for Grafana's sidecar, generated by `hack/make_monitoring.py`.
- **Alert `SemcacheVersionsMixed`**: more than one version in a namespace for 30 minutes, a rollout that has not
  finished.

### Fixed

- **The release page's CHANGELOG link was relative** and led nowhere. Release notes are now the CHANGELOG's section
  for the tag, with absolute links (`hack/release_notes.py`).
- The README's Tests section now names the end-to-end and kind checks CI runs.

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
