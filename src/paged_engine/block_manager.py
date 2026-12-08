"""Block allocator and per-sequence block tables (the "virtual memory" layer).

Analogy to an OS:
    physical block  ~ physical page frame
    block table     ~ per-process page table (logical block i -> physical block)
    ref count       ~ shared page mapping count (fork)
    copy-on-write   ~ COW page fault after fork()
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


class OutOfBlocksError(RuntimeError):
    pass


class BlockAllocator:
    """Fixed pool of `num_blocks` physical blocks with a free list and reference counts."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def refcount(self, block: int) -> int:
        return self._ref[block]

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocksError("no free KV blocks")
        b = self._free.popleft()
        assert self._ref[b] == 0, f"block {b} on free list with refcount {self._ref[b]}"
        self._ref[b] = 1
        return b

    def incref(self, block: int) -> None:
        if self._ref[block] <= 0:
            raise ValueError(f"incref on free block {block}")
        self._ref[block] += 1

    def free(self, block: int) -> None:
        """Drop one reference; the block returns to the free list at zero."""
        if self._ref[block] <= 0:
            raise ValueError(f"double free of block {block}")
        self._ref[block] -= 1
        if self._ref[block] == 0:
            self._free.append(block)

    def check_invariants(self) -> None:
        free = set(self._free)
        assert len(free) == len(self._free), "duplicate block on free list"
        for b in range(self.num_blocks):
            assert (b in free) == (self._ref[b] == 0), f"block {b} refcount/free-list mismatch"


@dataclass
class CopyOp:
    """Copy physical block src -> dst (issued by copy-on-write)."""

    src: int
    dst: int


class BlockManager:
    """Owns block tables for every live sequence on top of one `BlockAllocator`."""

    def __init__(self, num_blocks: int, block_size: int, watermark: float = 0.01) -> None:
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.tables: dict[int, list[int]] = {}
        # Keep a small reserve so admitting a new prompt doesn't immediately force
        # preemption of running sequences on their next decode step (as vLLM does).
        self.watermark_blocks = int(watermark * num_blocks)

    # ---- sizing helpers -------------------------------------------------
    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    @property
    def num_free(self) -> int:
        return self.allocator.num_free

    def usage(self) -> float:
        """Fraction of physical blocks in use (vLLM's 'KV cache usage')."""
        return self.allocator.num_used / self.allocator.num_blocks

    # ---- lifecycle ------------------------------------------------------
    def can_allocate(self, num_tokens: int) -> bool:
        need = self.blocks_needed(num_tokens)
        return self.num_free - need >= self.watermark_blocks

    def allocate(self, seq_id: int, num_tokens: int) -> None:
        """Give a new (or recomputing) sequence enough blocks for `num_tokens`."""
        if seq_id in self.tables:
            raise ValueError(f"seq {seq_id} already has a block table")
        need = self.blocks_needed(num_tokens)
        if need > self.num_free:
            raise OutOfBlocksError(f"need {need} blocks, {self.num_free} free")
        self.tables[seq_id] = [self.allocator.allocate() for _ in range(need)]

    def can_append_slot(self, seq_id: int, num_tokens_after: int) -> bool:
        """Whether writing token number `num_tokens_after` (1-based) needs at most the free pool."""
        return self.num_free >= self._blocks_for_append(seq_id, num_tokens_after)

    def _blocks_for_append(self, seq_id: int, num_tokens_after: int) -> int:
        table = self.tables[seq_id]
        if num_tokens_after > len(table) * self.block_size:
            return 1  # need a fresh block
        last = table[(num_tokens_after - 1) // self.block_size]
        return 1 if self.allocator.refcount(last) > 1 else 0  # COW copy needed

    def append_slot(self, seq_id: int, num_tokens_after: int) -> CopyOp | None:
        """Make sure the slot for token `num_tokens_after - 1` is writable by this sequence.

        Returns a CopyOp if the target block was shared and had to be copied (COW).
        """
        table = self.tables[seq_id]
        if num_tokens_after > len(table) * self.block_size:
            table.append(self.allocator.allocate())
            return None
        idx = (num_tokens_after - 1) // self.block_size
        old = table[idx]
        if self.allocator.refcount(old) == 1:
            return None
        new = self.allocator.allocate()  # may raise; caller checks can_append_slot first
        self.allocator.free(old)  # drop our reference to the shared block
        table[idx] = new
        return CopyOp(src=old, dst=new)

    def fork(self, parent_id: int, child_id: int) -> None:
        """Child shares every physical block of the parent (refcount += 1), like fork()."""
        if child_id in self.tables:
            raise ValueError(f"seq {child_id} already has a block table")
        table = list(self.tables[parent_id])
        for b in table:
            self.allocator.incref(b)
        self.tables[child_id] = table

    def free(self, seq_id: int) -> None:
        for b in self.tables.pop(seq_id):
            self.allocator.free(b)

    def check_invariants(self) -> None:
        self.allocator.check_invariants()
        counts = [0] * self.allocator.num_blocks
        for table in self.tables.values():
            for b in table:
                counts[b] += 1
        for b, c in enumerate(counts):
            assert c == self.allocator.refcount(b), (
                f"block {b}: {c} table references but refcount {self.allocator.refcount(b)}"
            )
