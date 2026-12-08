"""LLMEngine: glue between the scheduler, the block manager and the model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .block_manager import BlockManager
from .model import GPT2
from .paged_attention import AttentionMetadata
from .scheduler import Scheduler
from .sequence import Request, SamplingParams, SeqStatus, Sequence


@dataclass
class TokenEvent:
    """One generated token (what a streaming client receives)."""

    request_id: str
    seq_index: int
    token_id: int
    finished: bool
    finish_reason: str | None = None


@dataclass
class EngineStats:
    """Cumulative counters and raw latency observations (seconds)."""

    prompt_tokens: int = 0
    generation_tokens: int = 0
    preemptions: int = 0
    requests_finished: int = 0
    finished_reasons: dict[str, int] = field(default_factory=dict)
    steps: int = 0
    ttft: list[float] = field(default_factory=list)
    itl: list[float] = field(default_factory=list)
    e2e: list[float] = field(default_factory=list)


class LLMEngine:
    def __init__(
        self,
        model: GPT2,
        num_blocks: int,
        block_size: int = 16,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 2048,
        watermark: float = 0.01,
    ) -> None:
        self.model = model
        self.device = model.wte.weight.device
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.bm = BlockManager(num_blocks, block_size, watermark=watermark)
        self.scheduler = Scheduler(self.bm, max_num_seqs, max_num_batched_tokens)
        self.kv_caches = model.allocate_kv_cache(num_blocks, block_size, self.device)
        self.requests: dict[str, Request] = {}
        self.stats = EngineStats()

    # ---- public API ------------------------------------------------------
    def add_request(
        self,
        request_id: str,
        prompt_ids: list[int],
        params: SamplingParams | None = None,
        arrival_time: float | None = None,
    ) -> Request:
        params = params or SamplingParams()
        if not prompt_ids:
            raise ValueError("empty prompt")
        if request_id in self.requests:
            raise ValueError(f"duplicate request id {request_id}")
        total = len(prompt_ids) + params.max_tokens
        if total > self.model.cfg.n_positions:
            raise ValueError(f"prompt + max_tokens = {total} exceeds context {self.model.cfg.n_positions}")
        # Worst case every sample diverges and needs its own blocks.
        if params.n * self.bm.blocks_needed(total) > self.num_blocks:
            raise ValueError("request can never fit in the KV cache")
        if len(prompt_ids) > self.scheduler.max_num_batched_tokens:
            raise ValueError("prompt longer than max_num_batched_tokens (no chunked prefill)")
        req = Request(request_id, list(prompt_ids), params)
        if arrival_time is not None:
            req.arrival_time = arrival_time
        req.pending_forks = params.n - 1
        seq = Sequence(req, list(prompt_ids), len(prompt_ids), req.make_generator(0))
        req.seqs.append(seq)
        self.requests[request_id] = req
        self.scheduler.add(seq)
        return req

    def has_unfinished(self) -> bool:
        return self.scheduler.has_work()

    @property
    def num_running(self) -> int:
        return len(self.scheduler.running)

    @property
    def num_waiting(self) -> int:
        return len(self.scheduler.waiting)

    def kv_usage(self) -> float:
        return self.bm.usage()

    def live_tokens(self) -> int:
        """Token slots holding real K/V. Shared (forked) blocks are counted once."""
        seen: set[int] = set()
        total = 0
        for seq in self.scheduler.running:
            table = self.bm.tables[seq.seq_id]
            n = seq.num_computed
            for i, b in enumerate(table):
                if b in seen:
                    continue
                seen.add(b)
                total += max(0, min(self.block_size, n - i * self.block_size))
        return total

    def step(self) -> list[TokenEvent]:
        sched = self.scheduler.schedule()
        self.stats.preemptions = self.scheduler.num_preemptions
        if sched.is_empty:
            return []
        self._apply_copies(sched.copies)

        ids, pos, slots, ctx_lens, q_lens, logit_rows, tables = [], [], [], [], [], [], []
        bs = self.block_size
        for seq, n in sched.scheduled:
            start = seq.num_computed
            table = self.bm.tables[seq.seq_id]
            ids.extend(seq.token_ids[start : start + n])
            for p in range(start, start + n):
                pos.append(p)
                slots.append(table[p // bs] * bs + p % bs)
            ctx_lens.append(start + n)
            q_lens.append(n)
            logit_rows.append(len(ids) - 1)
            tables.append(table)
            if start == 0 and seq.num_preemptions == 0:
                self.stats.prompt_tokens += n
        width = max(len(t) for t in tables)
        bt = torch.zeros((len(tables), width), dtype=torch.long)
        for i, t in enumerate(tables):
            bt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        dev = self.device
        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=dev),
            block_tables=bt.to(dev),
            context_lens=ctx_lens,
            query_lens=q_lens,
            block_size=bs,
        )
        logits = self.model(
            torch.tensor(ids, dtype=torch.long, device=dev),
            torch.tensor(pos, dtype=torch.long, device=dev),
            self.kv_caches,
            meta,
            logits_indices=torch.tensor(logit_rows, dtype=torch.long, device=dev),
        )
        self.stats.steps += 1
        return self._process_outputs(sched.scheduled, logits)

    # ---- internals ------------------------------------------------------
    def _apply_copies(self, copies) -> None:
        if not copies:
            return
        src = torch.tensor([c.src for c in copies], dtype=torch.long, device=self.device)
        dst = torch.tensor([c.dst for c in copies], dtype=torch.long, device=self.device)
        for kc, vc in self.kv_caches:
            kc[dst] = kc[src]
            vc[dst] = vc[src]

    def _sample(self, seq: Sequence, logits: torch.Tensor) -> int:
        p = seq.request.params
        if p.temperature == 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits.float().cpu() / p.temperature, dim=-1)
        return int(torch.multinomial(probs, 1, generator=seq.generator).item())

    def _process_outputs(self, scheduled, logits: torch.Tensor) -> list[TokenEvent]:
        now = time.monotonic()
        events: list[TokenEvent] = []
        greedy = logits.argmax(dim=-1).tolist()
        for row, (seq, n) in enumerate(scheduled):
            seq.num_computed += n
            req = seq.request
            targets = [seq]
            if req.pending_forks:
                # Parallel sampling: children share every prompt block (refcount++);
                # they diverge on their first sampled token and COW on the next write.
                for i in range(req.pending_forks):
                    child = Sequence(req, list(seq.token_ids), seq.prompt_len, req.make_generator(i + 1))
                    child.num_computed = seq.num_computed
                    child.status = SeqStatus.RUNNING
                    self.bm.fork(seq.seq_id, child.seq_id)
                    req.seqs.append(child)
                    self.scheduler.running.append(child)
                    targets.append(child)
                req.pending_forks = 0
            for s in targets:
                tok = greedy[row] if req.params.temperature == 0 else self._sample(s, logits[row])
                events.append(self._append_token(s, tok, now))
        return events

    def _append_token(self, seq: Sequence, tok: int, now: float) -> TokenEvent:
        req = seq.request
        seq.token_ids.append(tok)
        self.stats.generation_tokens += 1
        if req.first_token_time is None:
            req.first_token_time = now
            self.stats.ttft.append(now - req.arrival_time)
        if seq.last_token_time is not None:
            self.stats.itl.append(now - seq.last_token_time)
        seq.last_token_time = now
        reason = None
        if len(seq.output_ids) >= req.params.max_tokens:
            reason = "length"
        elif not req.params.ignore_eos and tok == req.params.eos_token_id:
            reason = "stop"
        if reason:
            self.scheduler.finish(seq)
            if req.finished:
                req.finish_time = now
                self.stats.e2e.append(now - req.arrival_time)
                self.stats.requests_finished += 1
                fr = self.stats.finished_reasons
                fr[reason] = fr.get(reason, 0) + 1
        return TokenEvent(req.request_id, req.seqs.index(seq), tok, reason is not None, reason)

    def release(self, request_id: str) -> Request:
        """Forget a finished request (long-running servers must call this)."""
        req = self.requests[request_id]
        if not req.finished:
            raise ValueError(f"request {request_id} still running")
        return self.requests.pop(request_id)

    # ---- convenience ----------------------------------------------------
    def generate(
        self, prompts: list[list[int]], params: SamplingParams | None = None
    ) -> list[list[list[int]]]:
        """Run prompts to completion; returns [prompt][sample] -> output token ids."""
        base = len(self.requests)
        rids = [f"gen-{base + i}" for i in range(len(prompts))]
        for rid, p in zip(rids, prompts, strict=True):
            self.add_request(rid, p, params)
        while self.has_unfinished():
            self.step()
        return [[s.output_ids for s in self.requests[r].seqs] for r in rids]
