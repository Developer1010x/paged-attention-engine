# paged-attention-engine

[![ci](https://github.com/Developer1010x/paged-attention-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/paged-attention-engine/actions/workflows/ci.yml)

A small, readable LLM inference engine that implements the two ideas behind
modern LLM serving, from scratch in PyTorch, on real GPT-2 weights:

- **PagedAttention**: a block-based KV cache with block tables, a reference-counted
  block allocator, copy-on-write sharing and preemption by recomputation
  (Kwon et al., SOSP 2023).
- **Continuous (iteration-level) batching**: the batch is rebuilt at every
  forward pass, so requests join and leave mid-flight (Yu et al., OSDI 2022).

It ships with an OpenAI-style HTTP API with SSE streaming, Prometheus metrics
using vLLM's metric names, health and readiness probes, graceful SIGTERM
draining and a non-root container image, so it can be deployed and observed
like a real inference server. (Deployment manifests live in a separate
repository, `llm-serving-on-k8s`; this one is about the engine internals.)

For a teaching walk-through of the ideas (fragmentation, the OS paging analogy,
COW, swap vs recompute, interview questions), read **[EXPLAINED.md](EXPLAINED.md)**.

## Papers

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu,
  Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *Efficient Memory Management for Large
  Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) ·
  [doi:10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165)
- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun.
  *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
  [USENIX](https://www.usenix.org/conference/osdi22/presentation/yu)

All code here is original; it follows the papers' designs, not vLLM's source.

## Implemented vs not implemented

| | status | where |
|---|---|---|
| GPT-2 forward pass in own code, real OpenAI weights (safetensors from the HF Hub) | yes; logits match `transformers` within 1e-3 | `model.py`, `tests/test_hf_parity.py` |
| Fixed-size physical KV blocks, per-sequence block tables | yes | `block_manager.py` |
| Block allocator: free list, reference counts, invariant checker | yes | `BlockAllocator` |
| On-demand block allocation as sequences grow | yes | `BlockManager.append_slot` |
| Copy-on-write for shared blocks (parallel sampling, `n > 1`) | yes | `BlockManager.fork`, `append_slot` |
| Preemption by **recomputation** when out of blocks (FCFS, newest evicted first) | yes | `Scheduler._preempt` |
| Preemption by **swapping** to CPU memory | no (unified memory on Apple silicon makes it moot) | |
| Paged attention op (gather K/V through block tables) | yes, reference PyTorch, not a fused kernel | `paged_attention.py` |
| Continuous batching with mixed prefill + decode batches | yes | `scheduler.py`, `engine.py` |
| Static-batching, contiguous-cache baseline (same model and attention op) | yes | `static_engine.py` |
| Greedy and temperature sampling (seeded per sample) | yes | `engine.py` |
| Beam search, top-k/top-p, stop strings | no | |
| Automatic prefix caching *across* requests | no (sharing is within a request) | |
| Chunked prefill | no (prompts must fit `max_num_batched_tokens`) | |
| Tensor parallelism, multiple GPUs, CUDA kernels, fp16/quantised KV | no (fp32, single device: CPU or Apple MPS) | |
| HTTP API: `/v1/completions` (JSON and SSE), `/healthz`, `/readyz`, `/metrics` | yes, stdlib only | `server.py`, `metrics.py` |
| Graceful SIGTERM drain, env-var configuration, Docker image | yes | `server.py`, `Dockerfile` |

## Architecture

```
            HTTP clients (curl, OpenAI SDK, Prometheus)
                 |  POST /v1/completions   GET /metrics /readyz /healthz
                 v
  +---------------------------------------+
  | server.py   ThreadingHTTPServer        |   handler threads: parse, validate,
  |   EngineService ----submit queue----+  |   enqueue, stream tokens back (SSE)
  +-------------------------------------|--+
                                        v
  +--------------------------------------------------------------------+
  | engine.py  LLMEngine.step()   (one engine thread, one step per loop) |
  |                                                                    |
  |  scheduler.py  Scheduler          block_manager.py  BlockManager   |
  |   waiting deque  running list  <-> block tables {seq -> [phys ids]} |
  |   1. decode slot for each running   BlockAllocator: free list,     |
  |      seq; out of blocks => preempt  refcounts, fork, COW           |
  |      newest (recompute later)                                      |
  |   2. admit waiting (prefill) FCFS                                  |
  |                                                                    |
  |  build flat batch: token ids, positions, slot_mapping, block_tables|
  +----------------------------------|---------------------------------+
                                     v
  +--------------------------------------------------------------------+
  | model.py  GPT2.forward(tokens[T], positions[T], kv_caches, meta)   |
  |   per layer: qkv = c_attn(x)                                       |
  |              write_kv(k, v -> k_cache.view(-1)[slot_mapping])      |
  |              paged_attention(q, gather K/V via block_tables)       |
  |   KV pool per layer: k_cache, v_cache [num_blocks, block, H, D]    |
  +--------------------------------------------------------------------+
```

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make setup          # uv sync (runtime + dev deps)
make test-fast      # 28 tests, no model download, ~10 s
make test           # + parity with Hugging Face transformers (downloads GPT-2, ~550 MB)
make bench          # static vs paged benchmark, writes bench/results/
make serve-demo     # start server, wait for /readyz, stream a completion, scrape /metrics, SIGTERM
```

Use the engine from Python:

```python
from paged_engine.engine import LLMEngine
from paged_engine.model import load_gpt2, load_tokenizer
from paged_engine.sequence import SamplingParams

model, tok = load_gpt2("cpu"), load_tokenizer()
engine = LLMEngine(model, num_blocks=256, block_size=16)
out = engine.generate(
    [tok.encode("The capital of France is").ids], SamplingParams(max_tokens=16, temperature=0)
)
print(tok.decode(out[0][0]))
```

## HTTP API

```bash
make serve   # or: docker run -p 8000:8000 paged-attention-engine:dev

curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "Paged attention is", "max_tokens": 32, "temperature": 0}'

curl -sN localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "Paged attention is", "max_tokens": 32, "stream": true}'
```

| endpoint | behaviour |
|---|---|
| `POST /v1/completions` | OpenAI completions subset. Body: `prompt` (string or list of token ids), `max_tokens` (1–1024, default 16), `temperature` (0–5, default 1.0; 0 = greedy), `stream` (bool), `seed` (int, optional). `n` must be 1. Non-streaming returns `{id, object: "text_completion", created, model, choices: [{index, text, logprobs: null, finish_reason}], usage: {prompt_tokens, completion_tokens, total_tokens}}`. Streaming returns SSE `data: {...}` chunks (one per token, `finish_reason` set on the last) then `data: [DONE]`. Errors: 400 (validation, or prompt + max_tokens beyond the 1,024-token context; a streaming request gets the latter as an SSE error event after a 200), 413 (body > 1 MiB), 503 (not ready or draining). |
| `GET /healthz` | Liveness. `200 ok` as soon as the process is serving HTTP, including while weights load. |
| `GET /readyz` | Readiness. `200 ready` only after weights are loaded and the engine thread is running; `503 loading`, `503 draining` (after SIGTERM) or `503 load failed: ...`. |
| `GET /metrics` | Prometheus text format 0.0.4. |

Configuration (environment variables):

| variable | default | meaning |
|---|---|---|
| `MODEL` | `openai-community/gpt2` | Hugging Face repo of any GPT-2-family checkpoint |
| `NUM_KV_BLOCKS` | `512` | physical KV blocks (memory = blocks x block size x 72 KiB for GPT-2 small, fp32) |
| `BLOCK_SIZE` | `16` | tokens per block |
| `MAX_NUM_SEQS` | `32` | max sequences admitted to the running batch |
| `PORT` / `HOST` | `8000` / `0.0.0.0` | listen address |
| `DEVICE` | `cpu` | `cpu` or `mps` |
| `DRAIN_TIMEOUT_S` | `30` | on SIGTERM: stop admitting, finish in-flight requests for at most this long, then exit |

### Metrics

Names mirror vLLM's v1 metrics (`vllm/v1/metrics/loggers.py`) with the prefix
`paged_engine:` instead of `vllm:`, so vLLM dashboards port across by changing
the prefix. Every series carries a `model_name` label.

| metric | type | vLLM equivalent |
|---|---|---|
| `paged_engine:num_requests_running` | gauge | `vllm:num_requests_running` |
| `paged_engine:num_requests_waiting` | gauge (includes preempted) | `vllm:num_requests_waiting` |
| `paged_engine:kv_cache_usage_perc` | gauge, 0–1 fraction of blocks in use | `vllm:kv_cache_usage_perc` |
| `paged_engine:num_preemptions_total` | counter | `vllm:num_preemptions_total` |
| `paged_engine:prompt_tokens_total` | counter | `vllm:prompt_tokens_total` |
| `paged_engine:generation_tokens_total` | counter | `vllm:generation_tokens_total` |
| `paged_engine:request_success_total{finished_reason="stop"\|"length"}` | counter | `vllm:request_success_total` |
| `paged_engine:time_to_first_token_seconds` | histogram | `vllm:time_to_first_token_seconds` |
| `paged_engine:inter_token_latency_seconds` | histogram | `vllm:inter_token_latency_seconds` |
| `paged_engine:e2e_request_latency_seconds` | histogram | `vllm:e2e_request_latency_seconds` |
| `paged_engine:num_kv_blocks`, `paged_engine:kv_block_size` | gauge | (no equivalent; capacity context) |

Histogram buckets are this project's own choice (wider at the top end than a GPU
server needs); see `metrics.py`.

### Container

```bash
docker build -t paged-attention-engine:dev .                            # weights baked in
docker build --build-arg BAKE_WEIGHTS=0 -t paged-attention-engine:slim .  # weights fetched at start-up
docker run --rm -p 8000:8000 -e NUM_KV_BLOCKS=256 paged-attention-engine:dev
```

Multi-stage build on `python:3.12-slim-bookworm`, CPU-only torch wheels (the
lockfile pins Linux torch to the PyTorch CPU index), runs as UID 10001.

**Weights at build time vs at start-up.** Baking the weights in (the default)
makes the image about 0.5 GB larger, but the container never touches the
network when starting (`HF_HUB_OFFLINE=1` is set), so cold start is just
process start plus loading 0.5 GB from local disk, and it works in air-gapped
clusters. Fetching at start-up (`BAKE_WEIGHTS=0`) keeps the image small and lets
you change `MODEL` without rebuilding, but every cold start pays the download
(or needs an init container / shared volume pre-populating `HF_HOME`), and a
Hub outage becomes a scaling outage. For larger models the usual production
answer is neither: weights on a node-local or network volume, mounted read-only.

Measured locally (Docker 29 on colima, arm64 Linux VM on the M4; Low Power Mode on):

- `docker images` reports the baked image at 2.43 GB. The largest layers are the
  virtualenv (954 MB, mostly CPU torch) and the baked weights (550 MB).
- `docker run -d -p 18000:8000 -e NUM_KV_BLOCKS=256 paged-attention-engine:dev`:
  the server logged `ready: model=openai-community/gpt2 load_seconds=2.53`, and
  `/readyz` returned 200 within 4.4 s of `docker run` returning in a second run.
- `id` inside the container: `uid=10001(app) gid=10001(app)`.
- `docker stop` during a 120-token request: the log shows
  `signal 15: draining (timeout 30s)` then `drain complete; shutting down`
  16 s later, and the client received all 120 tokens with `finish_reason: "length"`.

Example `/metrics` after two requests (bucket lines omitted):

```
paged_engine:num_requests_running{model_name="openai-community/gpt2"} 0
paged_engine:num_requests_waiting{model_name="openai-community/gpt2"} 0
paged_engine:kv_cache_usage_perc{model_name="openai-community/gpt2"} 0
paged_engine:num_kv_blocks{model_name="openai-community/gpt2"} 256
paged_engine:kv_block_size{model_name="openai-community/gpt2"} 16
paged_engine:num_preemptions_total{model_name="openai-community/gpt2"} 0
paged_engine:prompt_tokens_total{model_name="openai-community/gpt2"} 13
paged_engine:generation_tokens_total{model_name="openai-community/gpt2"} 24
paged_engine:request_success_total{model_name="openai-community/gpt2",finished_reason="length"} 2
paged_engine:request_success_total{model_name="openai-community/gpt2",finished_reason="stop"} 0
paged_engine:time_to_first_token_seconds_sum{model_name="openai-community/gpt2"} 0.18892764100007753
paged_engine:time_to_first_token_seconds_count{model_name="openai-community/gpt2"} 2
paged_engine:inter_token_latency_seconds_sum{model_name="openai-community/gpt2"} 3.050111172999891
paged_engine:inter_token_latency_seconds_count{model_name="openai-community/gpt2"} 22
paged_engine:e2e_request_latency_seconds_sum{model_name="openai-community/gpt2"} 3.2390388139999686
paged_engine:e2e_request_latency_seconds_count{model_name="openai-community/gpt2"} 2
```

## Results

All numbers below come from a single run of `make bench` (output saved in
[`bench/results/`](bench/results/)). **Conditions: Apple M4 laptop on AC power,
Low Power Mode off, PyTorch 2.15.0 on the MPS backend (Apple GPU, not CUDA),
fp32.** No other benchmarks were running; the 1-minute load average was 1.89
at the start and 1.35 at the end (`uptime`). The whole run took 77 s. It is one
run, so there are no error bars; each pair of rows ran back to back on an
identical, seeded workload.

Setup: GPT-2 small, 40 requests, prompt lengths uniform in [16, 64] tokens,
output lengths uniform in [16, 192] tokens (EOS ignored), seed 0. **Both systems
get the same KV budget: 2,048 token slots (144 MiB in fp32).** Static batching
reserves 256 slots per request, so it batches at most 8; paged uses 128 blocks
of 16 tokens.

| rate (req/s) | system | throughput (tok/s) | e2e p50 (s) | e2e p99 (s) | TTFT p50 (s) | norm. latency (s/tok) | avg batch | KV: token states | KV: reserved | KV: internal frag | KV: unused | util. of allocated | preemptions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all at t=0 | static+contiguous | 236.9 | 9.24 | 18.17 | 7.72 | 0.146 | 5.0 | 25.1% | 16.6% | 58.3% | 0.0% | 25.1% | 0 |
| all at t=0 | paged+continuous | 449.7 | 5.08 | 9.55 | 0.11 | 0.060 | 13.2 | 65.9% | 0.0% | 4.8% | 29.3% | 93.5% | 34 |
| 2 | static+contiguous | 162.3 | 4.16 | 8.26 | 2.05 | 0.055 | 2.6 | 12.6% | 8.4% | 29.5% | 49.5% | 29.3% | 0 |
| 2 | paged+continuous | 207.5 | 1.39 | 2.97 | 0.01 | 0.014 | 2.9 | 14.0% | 0.0% | 1.0% | 84.9% | 92.2% | 0 |

Reading the table:

- **Offline (all 40 requests at t=0), where the system is saturated:** paged +
  continuous batching delivers **1.90x the throughput** (449.7 vs 236.9 tok/s)
  and **1.90x lower p99 latency** (9.55 vs 18.17 s), because the average running
  batch is 13.2 vs 5.0 sequences for the same memory.
- **Memory (offline):** in the static system only 25.1% of the KV pool holds
  token states; 16.6% is reserved for tokens not yet generated and 58.3% is lost
  to over-reservation and finished-but-held slots. That is in the range the
  paper reports for pre-vLLM systems ("only 20.4% - 38.2%"). In the paged system
  **93.5% of allocated memory holds token states**; the waste is internal
  fragmentation in each sequence's last block (4.8% of the pool), close to the
  vLLM blog's "under 4%". "Unused" for paged is free blocks, mostly while the
  queue drains at the end of the run, plus the 1% admission watermark.
- **Latency:** median time to first token falls from 7.72 s to 0.11 s offline
  and from 2.05 s to 0.01 s at 2 req/s, because new requests join the running
  batch at the next iteration instead of waiting for a whole batch to drain.
- **At 2 req/s the paged system is no longer saturated**, so its throughput is
  set by the arrival rate, not by the engine: the last request arrives at 18.7 s
  and the paged run finishes at 20.0 s (207.5 tok/s; 4,149 output tokens over
  40 requests at 2 req/s is about 207 tok/s of offered load). The throughput gap therefore narrows to 1.28x, while the
  latency gap widens: **p50 3.0x and p99 2.8x lower** (1.39 vs 4.16 s and 2.97 vs
  8.26 s), because static batching still makes arrivals wait for the current
  batch. With few sequences in flight, both systems leave most of the pool unused
  at this rate; util. of allocated stays at 92.2% for paged vs 29.3% for static.
- **Preemptions** (34 offline, 0 at 2 req/s) are the price of admitting
  aggressively under memory pressure: when blocks run out, the newest sequences
  are evicted and later recomputed. Throughput still nearly doubles.
- These are Apple-GPU numbers for a 124M-parameter model with a reference
  (unfused) attention op. Absolute tok/s say nothing about GPU serving with
  CUDA kernels; the ratios between the two systems are the point.

Correctness evidence (from `make test`): own GPT-2 logits match `transformers`
to `atol=1e-3`; greedy outputs for 5 prompts are token-identical to
`GPT2LMHeadModel.generate` while the engine is forced to preempt.

## Reproducing the results

```bash
git clone https://github.com/Developer1010x/paged-attention-engine
cd paged-attention-engine
make setup                 # uv sync; Python 3.12
make test                  # downloads GPT-2 small (~550 MB) on first run
make bench                 # ~80 seconds on the hardware above
# writes bench/results/results.json (raw numbers + environment) and RESULTS.md (the table)
```

`make bench` runs `bench/run_bench.py` with its defaults:
`--device mps` (falls back to `cpu`), `--num-requests 40`, `--rates 0,2`,
`--kv-tokens 2048`, `--max-len 256`, `--block-size 16`, `--prompt-len 16,64`,
`--output-len 16,192`, `--seed 0`. All are flags, for example
`uv run python bench/run_bench.py --device cpu --rates 0,1,4 --num-requests 100`.

Hardware used: Apple M4, macOS 26.7, PyTorch 2.15.0, MPS backend, fp32, on AC
power with **Low Power Mode off** (checked with `pmset -g`; the benchmark
records it in `results.json` as `low_power_mode`). Low Power Mode or other load
on the machine lowers absolute throughput substantially (an earlier run with
Low Power Mode on and other workloads running measured roughly 8.5–9x lower tok/s),
so check both before comparing numbers. The workload is seeded, so the requests
are identical between runs; timings are not.

## Design decisions & trade-offs

- **One model, one attention op for both systems.** The static baseline's
  contiguous cache is implemented as a paged cache whose block size equals the
  maximum length, one block per batch slot. The comparison therefore isolates
  memory management and scheduling from kernel quality.
- **A favourable baseline.** The static baseline does not pad prompts (each
  prompt is prefilled at its own length) and records a request as finished at
  its own last token rather than when its batch drains. Real static batching is
  usually worse than measured here.
- **Recompute, not swap.** Simpler (no CPU block allocator, no transfer
  scheduling), and on Apple silicon's unified memory, swapping would save
  nothing. The cost is repeated prefill FLOPs for preempted sequences.
- **Gather-then-attend in PyTorch, not a fused kernel.** The point is to make
  the memory layout and indexing explicit and testable. A production kernel
  would read blocks directly inside the attention loop.
- **fp32 throughout.** Makes the logits comparison with `transformers`
  meaningful (tolerance 1e-3) and keeps CPU and MPS behaviour identical. It
  doubles KV memory versus fp16.
- **Stdlib HTTP server, hand-written Prometheus exposition.** No web framework or
  client library to audit or keep patched; the whole serving surface is one
  file. The trade-off is fewer conveniences (no HTTP/1.1 keep-alive, no request
  cancellation when a streaming client disconnects).
- **Admission watermark.** Like vLLM, the scheduler keeps 1% of blocks free when
  admitting new prompts, so a freshly admitted request does not immediately
  force running ones out on the next decode step.
- **CI split.** The first CI job (lint and the 28 tests that use a tiny randomly
  initialised GPT-2) needs no download. The Hugging Face parity tests are marked
  `@pytest.mark.hf` and run in a second job that caches `~/.cache/huggingface/hub`
  with `actions/cache`, so only the first run downloads GPT-2. Both jobs have a
  10-minute timeout.

## Limitations

- Throughput numbers are for GPT-2 small (124M) in fp32 on a laptop. Absolute
  numbers say nothing about GPU serving; the *ratios* between the two systems
  are the point, and even they depend on the workload's length distribution.
- The reference paged attention materialises a padded gather per decode step,
  so attention cost grows with the longest context in the batch.
- No chunked prefill: a long prompt stalls every decoding sequence for that
  step, which shows up in inter-token latency.
- Recomputed sequences lose block sharing with their siblings.
- A streaming client that disconnects does not cancel its request; the engine
  finishes it.
- Prompts are random token ids in the benchmark; content does not affect
  compute, but EOS is ignored so outputs have the drawn length.

## Repository layout

```
src/paged_engine/   model, paged attention, block manager, scheduler, engine, server, metrics
bench/run_bench.py  workload generator + both systems + memory accounting
tests/              unit, integration, HTTP and Hugging Face parity tests
scripts/            serve_demo.sh
docs/               requirements and design
Dockerfile, .github/workflows/ci.yml, Makefile
```

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Licence

MIT, see [LICENSE](LICENSE).
