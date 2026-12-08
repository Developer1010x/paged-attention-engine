#!/usr/bin/env bash
# Start the server, wait until ready, stream one completion, show key metrics, then SIGTERM.
set -euo pipefail
UV="${UV:-uv}"
PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"

"$UV" run python -m paged_engine.server &
PID=$!
trap 'kill -TERM "$PID" 2>/dev/null || true' EXIT

start=$(date +%s)
until curl -sf "$BASE/readyz" >/dev/null; do
  if ! kill -0 "$PID" 2>/dev/null; then echo "server exited" >&2; exit 1; fi
  sleep 0.5
done
echo "ready after $(( $(date +%s) - start ))s"

echo "--- streaming completion ---"
curl -sN "$BASE/v1/completions" -H 'Content-Type: application/json' \
  -d '{"prompt": "The key idea behind paged attention is", "max_tokens": 32, "temperature": 0, "stream": true}'
echo
echo "--- non-streaming completion ---"
curl -s "$BASE/v1/completions" -H 'Content-Type: application/json' \
  -d '{"prompt": "Continuous batching means", "max_tokens": 24, "temperature": 0}'
echo
echo "--- /metrics (selection) ---"
curl -s "$BASE/metrics" | grep -E '^paged_engine:(num_requests|kv_cache_usage|prompt_tokens|generation_tokens|request_success|time_to_first_token_seconds_count|e2e_request_latency_seconds_sum)'

kill -TERM "$PID"
wait "$PID" || true
trap - EXIT
echo "server stopped cleanly"
