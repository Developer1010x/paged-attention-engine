# paged-attention-engine: requirements

This document describes what the engine does in version 0.1.0.

## Purpose

To show how PagedAttention and continuous batching work, with an engine small enough to read that
runs GPT-2 and can be operated like a server.

## Users

- Someone learning how LLM serving engines manage memory and scheduling.
- Someone who needs a small server to practise deployment and monitoring.

## Functional requirements

| ID | The engine must | Where |
|---|---|---|
| F1 | run GPT-2-family checkpoints with its own forward pass | `model.py` |
| F2 | store keys and values in fixed-size blocks found through per-sequence block tables | `block_manager.py`, `paged_attention.py` |
| F3 | share blocks between parallel samples and copy a block before writing to a shared one | `BlockManager.fork`, `append_slot` |
| F4 | let requests join and leave at every step | `scheduler.py` |
| F5 | preempt the newest sequence when blocks run out, and recompute it later | `Scheduler._preempt` |
| F6 | decode greedily or by temperature sampling | `engine.py` |
| F7 | serve `/v1/completions` (JSON or SSE), `/healthz`, `/readyz` and `/metrics` | `server.py`, `metrics.py` |
| F8 | finish requests in flight on SIGTERM, within a time limit | `server.py` |
| F9 | compare itself with static batching on the same KV budget | `bench/run_bench.py`, `static_engine.py` |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Logits match `transformers` within 1e-3 | `tests/test_hf_parity.py` |
| N2 | Preemption does not change greedy output | `tests/test_engine.py` |
| N3 | Block reference counts stay consistent | `tests/test_block_manager.py` |
| N4 | Most tests need no model download | tests marked `hf` run separately |
| N5 | The server needs no web framework | `server.py` uses the standard library |
| N6 | The container does not run as root | `Dockerfile` (UID 10001) |

## Environment

Python 3.11 or later (the `Makefile`, CI and image use 3.12). The server runs on the CPU or Apple
MPS; there is no CUDA support in the server configuration.

## Out of scope

- Swapping to host memory, prefix caching across requests and chunked prefill.
- Beam search, top-k, top-p and stop strings.
- `n` greater than 1 over HTTP.
- Multiple devices, and fp16 or quantised caches.
- Authentication, TLS and rate limiting: do not expose the server directly to the internet.
