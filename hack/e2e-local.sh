#!/usr/bin/env bash
# The end-to-end checks on this machine: the stub model server, two semcache replicas sharing a Redis 8, and
# hack/e2e_checks.py against them over real HTTP. Needs semcache installed (pip install -e .) and a Redis 8.
#
#   REDIS_URL=redis://localhost:6379/15 hack/e2e-local.sh
#
# The Redis database is flushed before and after; give it one nothing else uses.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${REDIS_URL:?set REDIS_URL to a Redis 8 database the test may flush}"
PORT_A=${PORT_A:-18780} PORT_B=${PORT_B:-18781} PORT_STUB=${PORT_STUB:-18790}
work=$(mktemp -d)
printf 'shop-a:sk-e2e-a\nshop-b:sk-e2e-b\n' > "$work/keys"
python - "$REDIS_URL" <<'PY'
import sys, redis
redis.from_url(sys.argv[1]).flushdb()
PY
pids=()
cleanup() {
  kill "${pids[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
  python -c 'import sys, redis; redis.from_url(sys.argv[1]).flushdb()' "$REDIS_URL" || true
  rm -rf "$work"
}
trap cleanup EXIT
python hack/stub_server.py "$PORT_STUB" & pids+=($!)
export SEMCACHE_UPSTREAM_URL=http://127.0.0.1:$PORT_STUB SEMCACHE_EMBED_URL=http://127.0.0.1:$PORT_STUB \
  SEMCACHE_EMBED_MODEL=bag-of-words SEMCACHE_STORE=redis SEMCACHE_REDIS_URL=$REDIS_URL SEMCACHE_PARTITION=caller \
  SEMCACHE_API_KEYS_FILE=$work/keys SEMCACHE_ADMIN_TOKEN=e2e-admin
semcache serve --port "$PORT_A" > "$work/a.log" 2>&1 & pids+=($!)
semcache serve --port "$PORT_B" > "$work/b.log" 2>&1 & pids+=($!)
for _ in $(seq 100); do
  curl -sf "localhost:$PORT_A/readyz" > /dev/null && curl -sf "localhost:$PORT_B/readyz" > /dev/null && break
  sleep 0.2
done
python hack/e2e_checks.py "http://127.0.0.1:$PORT_A" "http://127.0.0.1:$PORT_STUB" "http://127.0.0.1:$PORT_B" || {
  tail -20 "$work/a.log" "$work/b.log"; exit 1; }
