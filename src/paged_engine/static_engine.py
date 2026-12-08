"""Baseline: static (request-level) batching with contiguous, max-length KV preallocation.

This is how serving worked before Orca/vLLM (e.g. a naive HF `generate` loop or
FasterTransformer-style batching):

* Every batch slot reserves `max_len` contiguous KV slots up front, whatever the
  request's real length (internal fragmentation + reservation waste).
* A batch is formed from whatever has arrived, then runs until its *longest*
  member finishes. Finished members keep their slot (and keep being computed)
  and new arrivals wait for the whole batch to drain.

Implementation note: a contiguous cache is just a paged cache whose block size
is `max_len` and in which each sequence owns exactly one block. We reuse the
same model and attention op, so the comparison isolates memory management and
scheduling, not kernel quality.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .model import GPT2
from .paged_attention import AttentionMetadata


@dataclass
class StaticRequest:
    request_id: str
    prompt_ids: list[int]
    max_tokens: int
    arrival_time: float
    output_ids: list[int] | None = None
    first_token_time: float | None = None
    finish_time: float | None = None


class StaticBatchEngine:
    def __init__(self, model: GPT2, batch_size: int, max_len: int) -> None:
        self.model = model
        self.device = model.wte.weight.device
        self.batch_size = batch_size
        self.max_len = max_len
        # one "block" of max_len tokens per batch slot, allocated once
        self.kv_caches = model.allocate_kv_cache(batch_size, max_len, self.device)
        self.steps = 0

    def _forward(self, ids, pos, slots, ctx_lens, q_lens, tables):
        dev = self.device
        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=dev),
            block_tables=torch.tensor(tables, dtype=torch.long, device=dev),
            context_lens=ctx_lens,
            query_lens=q_lens,
            block_size=self.max_len,
        )
        rows, acc = [], 0
        for n in q_lens:
            acc += n
            rows.append(acc - 1)
        logits = self.model(
            torch.tensor(ids, dtype=torch.long, device=dev),
            torch.tensor(pos, dtype=torch.long, device=dev),
            self.kv_caches,
            meta,
            logits_indices=torch.tensor(rows, dtype=torch.long, device=dev),
        )
        self.steps += 1
        return logits.argmax(dim=-1).tolist()

    def run_batch(self, batch: list[StaticRequest], on_step=None) -> None:
        """Greedy-decode one static batch to completion (all members run max(max_tokens) steps)."""
        assert 0 < len(batch) <= self.batch_size
        L = self.max_len
        for r in batch:
            if len(r.prompt_ids) + max(b.max_tokens for b in batch) > L:
                raise ValueError("batch does not fit in max_len")
            r.output_ids = []
        # prefill: every member in one forward
        ids, pos, slots, ctx, ql = [], [], [], [], []
        for slot, r in enumerate(batch):
            n = len(r.prompt_ids)
            ids += r.prompt_ids
            pos += list(range(n))
            slots += [slot * L + p for p in range(n)]
            ctx.append(n)
            ql.append(n)
        tables = [[slot] for slot in range(len(batch))]
        toks = self._forward(ids, pos, slots, ctx, ql, tables)
        steps = max(r.max_tokens for r in batch)
        for step in range(steps):
            now = time.monotonic()
            for r, t in zip(batch, toks, strict=True):
                if len(r.output_ids) < r.max_tokens:
                    r.output_ids.append(t)
                    if r.first_token_time is None:
                        r.first_token_time = now
                    if len(r.output_ids) == r.max_tokens:
                        r.finish_time = now
            if on_step is not None:
                on_step(batch, ctx)
            if step == steps - 1:
                break
            # decode: every slot runs, including already-finished ones (wasted compute)
            ids = toks
            pos = list(ctx)
            slots = [slot * L + p for slot, p in enumerate(ctx)]
            ctx = [c + 1 for c in ctx]
            toks = self._forward(ids, pos, slots, ctx, [1] * len(batch), tables)
