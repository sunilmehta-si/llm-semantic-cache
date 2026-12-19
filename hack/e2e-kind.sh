#!/usr/bin/env bash
# The end-to-end checks on a kind cluster, with deploy/redis.yaml and deploy/semcache.yaml applied as shipped
# (only the image is swapped for the one built here). The stub model server answers as both "vllm" and
# "embeddings", the hosts the shipped ConfigMap names. Then a key is rotated in the Secret and must take effect
# in the running pods without a restart.
#
# It creates its own cluster and talks only to that cluster's context, never the current one. Meant for CI.
set -euo pipefail
cd "$(dirname "$0")/.."
. hack/e2e-kind.env
ctx="kind-$KIND_CLUSTER"
ns=semcache-e2e
k() { kubectl --context "$ctx" -n "$ns" "$@"; }
work=$(mktemp -d)
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; rm -rf "$work"' EXIT

kind create cluster --name "$KIND_CLUSTER" --image "$KIND_NODE_IMAGE" --wait 120s
docker build -t llm-semantic-cache:e2e .
kind load docker-image --name "$KIND_CLUSTER" llm-semantic-cache:e2e
kubectl --context "$ctx" create namespace "$ns"

# The stub, in the same base image semcache is built on, behind the two Services the ConfigMap points at.
python_image=$(sed -n 's/^FROM \(python:[^ ]*\).*/\1/p' Dockerfile)
k create configmap stub --from-file=stub_server.py=hack/stub_server.py
k apply -f - <<YAML
apiVersion: apps/v1
kind: Deployment
metadata: {name: stub}
spec:
  selector: {matchLabels: {app: stub}}
  template:
    metadata: {labels: {app: stub}}
    spec:
      containers:
        - name: stub
          image: $python_image
          command: [python, /stub/stub_server.py, "8000"]
          ports: [{containerPort: 8000}]
          readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 2}
          volumeMounts: [{name: stub, mountPath: /stub}]
      volumes: [{name: stub, configMap: {name: stub}}]
---
apiVersion: v1
kind: Service
metadata: {name: vllm}
spec: {selector: {app: stub}, ports: [{port: 8000}]}
---
apiVersion: v1
kind: Service
metadata: {name: embeddings}
spec: {selector: {app: stub}, ports: [{port: 8000}]}
YAML

printf 'shop-a:sk-e2e-a\nshop-b:sk-e2e-b\n' > "$work/api-keys"
k create secret generic semcache --from-literal=admin-token=e2e-admin --from-file=api-keys="$work/api-keys"
k apply -f deploy/redis.yaml
sed 's#image: ghcr.io/sunilmehta-si/llm-semantic-cache:.*#image: llm-semantic-cache:e2e#' deploy/semcache.yaml \
  | k apply -f -
for d in stub semcache-redis semcache; do k rollout status "deploy/$d" --timeout=180s; done

mapfile -t pods < <(k get pods -l app.kubernetes.io/name=semcache -o name)
[ "${#pods[@]}" -eq 2 ] || { echo "expected 2 semcache pods, got ${#pods[@]}"; exit 1; }
k port-forward "${pods[0]}" 18780:8080 > /dev/null & pids+=($!)
k port-forward "${pods[1]}" 18781:8080 > /dev/null & pids+=($!)
k port-forward deploy/stub 18790:8000 > /dev/null & pids+=($!)
for _ in $(seq 50); do
  curl -sf localhost:18780/readyz > /dev/null && curl -sf localhost:18781/readyz > /dev/null \
    && curl -sf localhost:18790/health > /dev/null && break
  sleep 0.2
done

python hack/e2e_checks.py http://127.0.0.1:18780 http://127.0.0.1:18790 http://127.0.0.1:18781

# The trial Redis has no password, so its NetworkPolicy lets only semcache in: semcache's own checks above went
# through it, and a pod without semcache's label must not reach it.
redis_image=$(sed -n 's/^ *image: \(redis:.*\)$/\1/p' deploy/redis.yaml)
k run stranger --image="$redis_image" --restart=Never --labels=app=stranger \
  --command -- sh -c 'timeout 10 redis-cli -h semcache-redis ping || echo unreachable'
k wait --for=jsonpath='{.status.phase}'=Succeeded pod/stranger --timeout=90s
[ "$(k logs stranger | tail -1)" = unreachable ] || { k logs stranger; echo "FAIL a pod without semcache's label reached Redis"; exit 1; }
echo "ok   a pod without semcache's label cannot reach Redis"

# Kubernetes gives the pods SEMCACHE_PORT, SEMCACHE_SERVICE_HOST and so on for the Service named semcache; none of
# them may be taken for a misspelt setting.
if k logs "${pods[0]}" | grep -q "is not a semcache setting"; then
  k logs "${pods[0]}" | grep "is not a semcache setting"
  echo "FAIL Service variables reported as unknown settings"; exit 1
fi
echo "ok   no Service variable reported as an unknown setting"

# Rotate shop-a's key. The kubelet updates the mounted Secret within its sync period (about a minute), and semcache
# re-reads the file within 10 s of that; the pod is not restarted.
restarts_before=$(k get "${pods[0]}" -o jsonpath='{.status.containerStatuses[0].restartCount}')
printf 'shop-a:sk-e2e-a2\nshop-b:sk-e2e-b\n' > "$work/api-keys"
k create secret generic semcache --from-literal=admin-token=e2e-admin --from-file=api-keys="$work/api-keys" \
  --dry-run=client -o yaml | k apply -f -
ask() {
  curl -s -o /dev/null -w '%{http_code}' -H "authorization: Bearer $1" -H 'content-type: application/json' \
    -d '{"model":"stub","temperature":0,"messages":[{"role":"user","content":"rotation"}]}' \
    localhost:18780/v1/chat/completions
}
for i in $(seq 180); do
  [ "$(ask sk-e2e-a2)" = 200 ] && break
  sleep 1
done
[ "$(ask sk-e2e-a2)" = 200 ] || { echo "FAIL the rotated key was not accepted within 180 s"; exit 1; }
[ "$(ask sk-e2e-a)" = 401 ] || { echo "FAIL the old key is still accepted"; exit 1; }
[ "$(k get "${pods[0]}" -o jsonpath='{.status.containerStatuses[0].restartCount}')" = "$restarts_before" ] \
  || { echo "FAIL the pod restarted"; exit 1; }
echo "ok   rotated key accepted after ${i} s without a restart, old key refused"
