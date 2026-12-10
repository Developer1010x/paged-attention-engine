# paged-attention-engine: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## One engine step

```mermaid
flowchart TD
    S[Scheduler: give each running sequence its next slot] --> P{Enough blocks?}
    P -->|no| E[Preempt the newest sequence] --> P
    P -->|yes| A{Anything preempted?}
    A -->|no| W[Admit waiting requests in arrival order]
    A -->|yes| C[Apply copy-on-write copies]
    W --> C
    C --> F[One forward pass: prefill and decode tokens together]
    F --> T[Pick tokens, emit events, free finished sequences]
```

## Modules (`src/paged_engine/`)

| Module | Responsibility |
|---|---|
| `block_manager.py` | free list, reference counts and block tables |
| `sequence.py` | requests, sequences and sampling parameters |
| `scheduler.py` | what runs at each step |
| `engine.py` | build the batch, run the model, handle outputs |
| `model.py` | GPT-2 and weight loading |
| `paged_attention.py` | write K/V to slots and read them through block tables |
| `static_engine.py` | the baseline used by the benchmark |
| `server.py`, `metrics.py` | HTTP front end and Prometheus output |

## Memory layout

Each layer has a key pool and a value pool of shape
`[num_blocks, block_size, num_heads, head_dim]`. Token `i` of a sequence is in block
`table[i // block_size]` at offset `i % block_size`. For GPT-2 small in fp32 one token takes
72 KiB across all layers.

## Threads

One engine thread owns the engine. HTTP handler threads validate requests, put them on a queue
and read tokens from a per-request queue. Weights load in a separate thread, so `/healthz` answers
before `/readyz` does.

## Errors

Invalid input is rejected with 400 before it reaches the engine. A request the engine refuses
(for example, too long for the context) returns 400, or an SSE error event if it asked to
stream. If an engine step fails, every request in flight receives an error, the engine thread
stops and `/readyz` returns 503.

## Decisions and trade-offs

- The same model and attention code serve both the paged engine and the baseline, so the benchmark
  compares memory management and scheduling only.
- Recomputation instead of swapping: simpler, at the cost of repeated prefill work.
- Attention gathers blocks into a padded tensor: easy to check, slower than a fused kernel.
