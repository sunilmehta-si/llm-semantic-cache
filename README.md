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

1. **Bypass.** Streaming, tool calls, `n > 1`, `temperature` above `SEMCACHE_MAX_TEMPERATURE` (default 0, and
   a request without `temperature` counts as OpenAI's default of 1), and `Cache-Control: no-cache` go straight to
   the model. These answers are not repeatable, so serving a stored one would be wrong.
2. **Exact match.** Same scope, same question after lower-casing and collapsing whitespace. No embedding call.
3. **Semantic match.** The question is embedded (any `POST /v1/embeddings` server) and compared, by cosine
   similarity, with the questions stored **in the same scope**. At or above `SEMCACHE_THRESHOLD` the stored answer
   is returned with `x-semcache: semantic` and `x-semcache-similarity`.
4. **Miss.** The request goes to the model. A complete answer (`finish_reason: stop`, no tool calls) is stored; an
   error or a cut-off answer is not.

**Scope** is everything except the last user message: model, system prompt, earlier turns, `max_tokens`,
sampling settings, `response_format`, `stop`. Only the last user message is compared by meaning. So "What is
the refund window?" under one shop's system prompt never gets the answer written for another shop, and the
same question after a different conversation is a different question.

Every response says what happened: `x-semcache: exact | semantic | miss | bypass`, plus `x-semcache-bypass`
(the reason), `x-semcache-upstream` (`primary` or `fallback`) and `x-semcache-shared` (see below).

## What keeps it safe under load

- **Single-flight.** 50 identical requests that miss at the same time make **one** model call; the other 49 wait
  for it (`semcache_singleflight_shared_total`). The call runs as its own task, so a client that disconnects
  does not cancel the answer the others are waiting for. A failure is shared the same way, and the next request
  tries again.
- **Circuit breaker per upstream.** After `SEMCACHE_BREAKER_FAILURES` consecutive failures (connection errors,
  429, 5xx) the upstream is skipped for `SEMCACHE_BREAKER_RESET_SECONDS`, then one trial request decides whether
  it is back. A 400 is the request's fault and is returned as is, not retried.
- **Fallback.** With `SEMCACHE_FALLBACK_URL` set, a failed or skipped primary is followed by the fallback, with
  the model renamed to `SEMCACHE_FALLBACK_MODEL` if set. With every breaker open the answer is `503` with
  `Retry-After`.
- **Fail open.** If the embedding server is down, requests go to the model as if the cache were not there
  (`x-semcache-bypass: embed-error`).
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

Point any OpenAI client at `http://localhost:8080/v1`. Every setting is a `SEMCACHE_*` environment variable;
see [semcache/config.py](semcache/config.py). `/healthz`, `/readyz` (checks the store) and `/metrics`.

## Metrics

| Metric | What it tells you |
|---|---|
| `semcache_requests_total{result}` | hit rate: exact, semantic, miss, bypass |
| `semcache_bypass_total{reason}` | why requests skipped the cache |
| `semcache_best_similarity` | similarity of the closest stored question, hit or not: where to put the threshold |
| `semcache_tokens_saved_total` | completion tokens served from the cache instead of generated |
| `semcache_singleflight_shared_total` | duplicate misses that did not reach the model |
| `semcache_upstream_requests_total{upstream,outcome}` | primary and fallback calls, errors, breaker skips |
| `semcache_breaker_open{upstream}` | 1 while a breaker is open |
| `semcache_lookup_seconds` | embedding + search time per cacheable request |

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

That is why the default threshold is 0.95, why the exact-match path runs first, why every hit is labelled with
its similarity, and why `semcache_best_similarity` is exported: the right threshold depends on the traffic.

## Tests

```bash
pip install -e '.[dev]' -c requirements-tested.txt
pytest                                                        # memory store
SEMCACHE_TEST_REDIS_URL=redis://localhost:6379/0 pytest      # and Redis 8
```

CI runs ruff, the tests against a Redis 8 service (a skipped Redis test fails the build), an OSV scan of the
pinned dependencies, and a Docker build. Dependencies, actions and images are pinned and updated by Dependabot
after a 14-day cooldown.

## License

MIT
