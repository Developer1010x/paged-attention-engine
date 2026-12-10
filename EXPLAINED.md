# PagedAttention and continuous batching, explained

A teaching companion to the code in this repository. It assumes you know what a
transformer is, but not how production LLM servers manage memory. Every claim
about this codebase points to a file; every number quoted from the papers is
quoted with its source.

- vLLM / PagedAttention: Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Orca: Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. [USENIX](https://www.usenix.org/conference/osdi22/presentation/yu)

---

## 1. Why the KV cache dominates serving memory

Autoregressive decoding produces one token per forward pass. Attention for the
new token needs the keys and values of **every previous token** in the
sequence. Recomputing them each step would make generation quadratic, so
servers keep them: the **KV cache**.

Its size per token is

```
2 (K and V) x num_layers x hidden_size x bytes_per_element
```

| model | per-token KV | 1,024-token sequence |
|---|---|---|
| GPT-2 small (12 layers, 768 hidden), fp32 as used here | 2 x 12 x 768 x 4 = 73,728 B (72 KiB) | 72 MiB |
| OPT-13B (40 layers, 5120 hidden), fp16 — the paper's example | 800 KB | the paper quotes up to 1.6 GB for 2,048 tokens |

The vLLM paper (§1) reports that for a 13B model on a 40 GB A100, roughly 65%
of memory holds weights and close to 30% holds the dynamic per-request state
(the KV cache). Weights are fixed; the KV cache is the part that grows with
the number of concurrent requests. **Batch size, and therefore throughput, is
bounded by how many sequences' KV caches fit in memory.** Any byte wasted in
the cache is a request you cannot batch.

## 2. Where the memory goes: three kinds of waste

Before vLLM, systems stored each request's KV cache in one **contiguous**
tensor sized for the maximum possible length, because the output length is not
known in advance. That causes:

1. **Reservation** – slots reserved for tokens the request *will* generate but
   has not yet. They are idle now, and could have held another request.
2. **Internal fragmentation** – slots reserved beyond the request's true final
   length (you reserved 2,048, it stopped at 300). Wasted for its whole life.
3. **External fragmentation** – gaps between contiguous allocations of
   different sizes that no new request fits into (the classic `malloc` problem).

The paper measures that in existing systems "only 20.4% - 38.2% of the KV
cache memory is used to store the actual token states" (§1, Fig. 2). The
launch blog summarises it as existing systems wasting "60% - 80% of memory due
to fragmentation and over-reservation", while vLLM's waste is "under 4%".

This repository measures the same breakdown for its two systems: see the
`KV:` columns in the README results and `MemTracker` in `bench/run_bench.py`.

## 3. The operating-system analogy

PagedAttention applies virtual memory to the KV cache:

| OS concept | PagedAttention concept | here |
|---|---|---|
| physical page frame | fixed-size **KV block** (e.g. 16 tokens) | one row of `k_cache[num_blocks, block_size, H, D]` |
| process | sequence | `Sequence` in `sequence.py` |
| virtual page number | logical block index = `position // block_size` | |
| page table | **block table**: logical block -> physical block | `BlockManager.tables` |
| free-frame list | free block list | `BlockAllocator._free` |
| shared page mapping count | **reference count** | `BlockAllocator._ref` |
| `fork()` + copy-on-write | parallel sampling / shared prefix + **COW** | `BlockManager.fork`, `append_slot` |
| swapping to disk | swap blocks to CPU memory | *not implemented* |
| demand paging | allocate a block only when the previous one fills | `BlockManager.append_slot` |

Consequences:

- **No external fragmentation**: every block is the same size, so any free
  block serves any sequence.
- **Internal fragmentation is bounded** by `block_size - 1` tokens per sequence
  (only the last block is partly empty).
- **No reservation**: blocks are allocated on demand as tokens are generated.

## 4. Block tables, concretely

With `block_size = 4`, a 10-token sequence might map like this:

```
logical blocks:   [ t0 t1 t2 t3 ][ t4 t5 t6 t7 ][ t8 t9 __ __ ]
block table:            7               2              9
physical pool:  ... | 2: t4..t7 | ... | 7: t0..t3 | ... | 9: t8 t9 . . |
```

Token at position `p` lives at physical slot
`table[p // block_size] * block_size + p % block_size`. The engine computes
this **slot mapping** for every token in the batch (`LLMEngine.step`), and each
layer scatters the new K/V into those slots (`write_kv`) before attending.

Attention then **gathers** each sequence's K/V through its block table
(`paged_attention` in `paged_attention.py`). The real vLLM CUDA kernel fuses
that gather into the attention loop, reading block by block; our reference
implementation materialises the gather with PyTorch indexing. The maths and the
memory layout are identical, and `tests/test_paged_attention.py` checks the
output against plain attention over a contiguous padded cache.

## 5. Sharing and copy-on-write

With **parallel sampling** (`n > 1`: several completions for one prompt), every
sample has the same prompt. Instead of storing it `n` times:

1. Prefill the prompt once.
2. `fork` the sequence `n - 1` times: each child gets a *copy of the block
   table* (cheap) pointing at the *same physical blocks*; each block's
   reference count goes up by one.
3. Samples diverge at their first generated token. When a sample is about to
   write into a block whose refcount is > 1 (the half-filled last prompt
   block), the block manager allocates a fresh block, records a copy
   `src -> dst`, and repoints *only that sample's* table entry. The engine
   performs the copy on the cache tensors before the forward pass.
4. Full prompt blocks are never written again, so they stay shared for the
   life of the request.

`tests/test_engine.py::test_parallel_sampling_shares_prompt_blocks_and_cows`
checks the sharing (refcount = n, then copied last block per sample) and that
each sample's output equals an independent run with the same random stream,
which proves no sample ever saw another's writes.

The paper reports memory savings of 6.1%–9.8% for parallel sampling and
37.6%–55.2% for beam search (§6.3; beam search shares much more because beams
keep sharing as they progress). Beam search is not implemented here.

## 6. Preemption: swap vs recompute

Because blocks are allocated on demand, the cache can run out mid-generation.
The scheduler must evict someone. vLLM evicts **all-or-nothing per sequence**
(a sequence's blocks are only useful together) and chooses the latest arrival
first, preserving first-come-first-served fairness.

Two ways to bring an evicted sequence back:

- **Swap**: copy its blocks to CPU memory; copy back later. Costs PCIe bandwidth
  proportional to the cache size; needs a CPU block allocator.
- **Recompute**: drop the blocks. Later, run the prompt *plus all tokens
  generated so far* as one prefill. Prefill is highly parallel, so this is
  often cheaper than it sounds; generated tokens are kept, so no work is lost
  from the user's point of view.

The paper's ablation (§7.3) finds the two comparable for medium block sizes
(16–64); small blocks make swapping inefficient because each transfer is tiny.
This repository implements **recompute only** (`Scheduler._preempt`). On Apple
silicon, CPU and GPU share unified memory, so "swapping to host memory" would
save nothing. `tests/test_engine.py::test_preemption_by_recompute_preserves_outputs`
forces preemption with a deliberately small pool and asserts the output is
token-for-token identical to a run with no cache reuse at all, and
`tests/test_hf_parity.py` does the same against Hugging Face `generate`.

## 7. Continuous batching vs static batching

**Static (request-level) batching**: collect a batch, run it until the
*longest* request finishes, then take the next batch. Short requests sit idle
(still occupying a slot and still being computed) while long ones finish, and
newly arrived requests wait for the whole batch to drain.

**Continuous (iteration-level) batching**, introduced by Orca ("schedules
execution at the granularity of iteration (instead of request)"): the scheduler
runs **every forward pass**. Finished sequences leave immediately; waiting
requests join at the very next iteration. The Orca abstract reports a 36.9x
throughput improvement over FasterTransformer at the same latency on GPT-3 175B.

Orca's second idea, **selective batching**, lets requests of different lengths
share a forward pass: token-wise operations (layer norm, MLP, projections) run
on the flattened tokens of all sequences together, while attention is done per
sequence. This engine does exactly that: `GPT2.forward` takes one flat `[T]`
token batch that mixes prefill chunks and single decode tokens, and only
`paged_attention` looks at sequence boundaries.

Continuous batching and paged memory are complementary: continuous batching
creates the *opportunity* to add requests at any step; paged memory frees the
*space* to do so, because nothing is reserved for future tokens.

## 8. File tour

| file | what it does |
|---|---|
| `src/paged_engine/model.py` | GPT-2 written from scratch; loads OpenAI's weights from the HF Hub (safetensors), transposing HF's `Conv1D` weights; allocates the per-layer block pools. |
| `src/paged_engine/paged_attention.py` | `AttentionMetadata`, `write_kv` (scatter by slot mapping), `paged_attention` (gather by block table; batched decode path + per-sequence prefill path), `contiguous_attention` reference. |
| `src/paged_engine/block_manager.py` | `BlockAllocator` (free list, refcounts, invariants) and `BlockManager` (block tables, on-demand growth, fork, copy-on-write, watermark). |
| `src/paged_engine/sequence.py` | `SamplingParams`, `Request`, `Sequence` state. |
| `src/paged_engine/scheduler.py` | Waiting/running queues, FCFS, preemption by recompute, admission under token, sequence and block budgets. |
| `src/paged_engine/engine.py` | `LLMEngine.step()`: schedule -> COW copies -> build flat batch + slot mapping -> forward -> sample -> fork/finish. Collects stats. |
| `src/paged_engine/static_engine.py` | Baseline: static batching with a contiguous `max_len` reservation per slot, same model and kernel. |
| `src/paged_engine/server.py` | Stdlib HTTP server: `/v1/completions` (JSON + SSE), `/healthz`, `/readyz`, `/metrics`, env config, SIGTERM drain. |
| `src/paged_engine/metrics.py` | Prometheus text exposition with vLLM-style metric names. |
| `bench/run_bench.py` | Synthetic Poisson workload; throughput, latency percentiles, KV memory breakdown. |
| `tests/` | Allocator invariants, COW, paged == contiguous, scheduler and preemption, HTTP and metrics, parity with Hugging Face. |

## 9. Interview questions

**1. Why is LLM serving memory-bound rather than compute-bound during decode?**
Each decode step processes one token per sequence, so the matrix multiplies are
thin (batch x hidden) and the time is dominated by reading weights and the KV
cache from memory. Throughput rises almost linearly with batch size until
compute saturates, so the binding constraint is how many sequences' KV caches
fit. That is why KV memory efficiency turns directly into throughput.

**2. How big is the KV cache for one token, and what drives it?**
`2 x layers x hidden x bytes`. For GPT-2 small in fp32 that is 72 KiB; for
OPT-13B in fp16 it is 800 KB. Grouped-query attention, multi-query attention
and KV quantisation all attack the `hidden` and `bytes` terms.

**3. Distinguish internal fragmentation, external fragmentation and reservation in the KV cache.**
Internal: slots reserved inside an allocation that the request will never use
(it stopped early). External: free memory split into gaps too small for a new
contiguous allocation. Reservation: slots for tokens the request will produce
later, unusable by others meanwhile. Paging removes external fragmentation and
reservation and caps internal fragmentation at under one block per sequence.

**4. What is a block table, and how is a token's physical location computed?**
A per-sequence array mapping logical block `i` to a physical block id. Token
`p` lives at `table[p // B] * B + p % B` in the flat pool, where `B` is the
block size. It is the KV-cache equivalent of a page table.

**5. How do you pick the block size?**
Small blocks reduce internal fragmentation and increase sharing granularity,
but make the attention kernel do more, smaller gathers (worse memory-access
efficiency and more block-table overhead). Large blocks are the reverse, and in
the limit (block = max length) you are back to contiguous allocation. vLLM
defaults to 16.

**6. How does copy-on-write work for parallel sampling, and why does only the last block get copied?**
Children share the parent's blocks with refcounts incremented. A write to a
block with refcount > 1 triggers allocation of a new block, a copy, and a
table update for the writer only. Full prompt blocks are never written again,
so only the partially filled last block is ever copied.

**7. When the cache is full, which sequence do you preempt, and how do you resume it?**
vLLM preempts the most recently arrived running sequence (keeps FCFS
fairness) and frees all its blocks. It resumes by swapping blocks back from
CPU memory or by recomputing the prompt plus generated tokens as a single
prefill. Recompute needs no CPU memory and no transfer; swapping avoids
recomputation FLOPs. Here, recompute is implemented.

**8. What is continuous batching and why does it improve both throughput and latency?**
The batch is re-formed at every iteration rather than every request. Finished
sequences free their slot immediately and new ones start at the next step, so
the hardware is not spent on padding or on finished sequences, and new
requests do not queue behind a long batch. Time-to-first-token falls and
throughput rises.

**9. Why must the engine mix prefill and decode tokens in one batch, and what problems does that cause?**
Without mixing, either decodes stall while a prefill runs or new prompts wait.
Mixing needs per-token metadata (positions, slot mapping, per-sequence query
lengths) and an attention op that handles variable query lengths. The cost: a
long prefill inflates the step time for every decoding sequence, which hurts
inter-token latency. Chunked prefill (splitting long prompts across steps)
addresses this; it is not implemented here.

**10. How would you monitor a vLLM-style server in Kubernetes, and which signals drive autoscaling?**
Readiness should flip only after weights load (cold start can be minutes for
large models). Key metrics: `num_requests_waiting` (queue depth, the best
scale-out signal), `kv_cache_usage_perc` (memory pressure),
`num_preemptions_total` (thrashing: you are over-admitting), time-to-first-token
and inter-token latency histograms (user-facing SLOs). Scale on queue depth or
TTFT p95 rather than CPU utilisation, which says little for accelerator-bound
work.
