"""Iteration-level (continuous) batching scheduler, after Orca and vLLM.

Every engine step the scheduler rebuilds the batch from scratch:

1. Running sequences each need one more KV slot for their next decode token.
   If the block pool cannot supply it, the *most recently arrived* running
   sequence is preempted (its blocks are freed and it goes back to the front of
   the waiting queue to be recomputed later). FCFS: older requests keep priority.
2. If nothing was preempted this step, waiting requests are admitted in FCFS
   order while there is a sequence slot, token budget and KV room for their
   whole prompt (prefill). New work therefore joins the batch at the very next
   iteration instead of waiting for the current batch to drain.

Prefill and decode tokens share one forward pass (a "mixed" batch).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .block_manager import BlockManager, CopyOp
from .sequence import SeqStatus, Sequence


@dataclass
class SchedulerOutput:
    scheduled: list[tuple[Sequence, int]] = field(default_factory=list)  # (seq, query tokens)
    copies: list[CopyOp] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.scheduled


class Scheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int = 2048,
    ) -> None:
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        seq.status = SeqStatus.WAITING
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence, out: SchedulerOutput) -> None:
        """Preemption by recomputation: drop the KV, keep the tokens."""
        self.bm.free(seq.seq_id)
        seq.num_computed = 0
        seq.status = SeqStatus.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)
        out.preempted.append(seq)

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()

        # --- 1. decode step for everything already running -------------
        queue = deque(sorted(self.running, key=lambda s: (s.arrival_time, s.seq_id)))
        kept: list[Sequence] = []
        while queue:
            seq = queue.popleft()
            n_after = seq.num_tokens  # the last sampled token gets its K/V written now
            ok = True
            while not self.bm.can_append_slot(seq.seq_id, n_after):
                if queue:
                    self._preempt(queue.pop(), out)  # lowest priority = newest
                else:
                    self._preempt(seq, out)
                    ok = False
                    break
            if ok:
                op = self.bm.append_slot(seq.seq_id, n_after)
                if op is not None:
                    out.copies.append(op)
                kept.append(seq)
                out.scheduled.append((seq, n_after - seq.num_computed))
        self.running = kept

        # --- 2. admit waiting sequences (prefill / recompute) ----------
        if not out.preempted:
            budget = self.max_num_batched_tokens - sum(n for _, n in out.scheduled)
            while self.waiting and len(self.running) < self.max_num_seqs:
                seq = self.waiting[0]
                n = seq.num_tokens
                if n > budget or not self.bm.can_allocate(n):
                    break
                self.waiting.popleft()
                self.bm.allocate(seq.seq_id, n)
                seq.status = SeqStatus.RUNNING
                self.running.append(seq)
                out.scheduled.append((seq, n))
                budget -= n
        return out

    def finish(self, seq: Sequence) -> None:
        seq.status = SeqStatus.FINISHED
        self.bm.free(seq.seq_id)
        self.running.remove(seq)
