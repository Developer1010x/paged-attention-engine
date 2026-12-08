import random

import pytest

from paged_engine.block_manager import BlockAllocator, BlockManager, OutOfBlocksError


def test_allocator_free_list_and_refcounts():
    a = BlockAllocator(4)
    blocks = [a.allocate() for _ in range(4)]
    assert sorted(blocks) == [0, 1, 2, 3] and a.num_free == 0
    with pytest.raises(OutOfBlocksError):
        a.allocate()
    a.incref(blocks[0])
    a.free(blocks[0])
    assert a.num_free == 0 and a.refcount(blocks[0]) == 1  # still referenced once
    a.free(blocks[0])
    assert a.num_free == 1
    with pytest.raises(ValueError):
        a.free(blocks[0])  # double free
    with pytest.raises(ValueError):
        a.incref(blocks[0])  # incref of a free block
    a.check_invariants()


def test_block_table_growth():
    bm = BlockManager(num_blocks=8, block_size=4, watermark=0)
    bm.allocate(1, 5)  # 5 tokens -> 2 blocks
    assert len(bm.tables[1]) == 2
    assert bm.append_slot(1, 6) is None and len(bm.tables[1]) == 2  # fits in block 2
    assert bm.append_slot(1, 9) is None and len(bm.tables[1]) == 3  # token 9 needs block 3
    bm.check_invariants()
    bm.free(1)
    assert bm.num_free == 8
    bm.check_invariants()


def test_fork_shares_blocks_and_cow_on_write():
    bm = BlockManager(num_blocks=8, block_size=4, watermark=0)
    bm.allocate(1, 6)  # blocks [b0 full, b1 half]
    bm.fork(1, 2)
    b0, b1 = bm.tables[1]
    assert bm.tables[2] == [b0, b1]
    assert bm.allocator.refcount(b0) == 2 and bm.allocator.refcount(b1) == 2
    bm.check_invariants()

    # seq 2 writes token 7, which lands in shared block b1 -> copy-on-write
    op = bm.append_slot(2, 7)
    assert op is not None and op.src == b1 and op.dst != b1
    assert bm.tables[2] == [b0, op.dst]
    assert bm.allocator.refcount(b1) == 1 and bm.allocator.refcount(op.dst) == 1
    # seq 1 now owns b1 alone: no copy needed
    assert bm.append_slot(1, 7) is None
    # the full prefix block stays shared
    assert bm.allocator.refcount(b0) == 2
    bm.check_invariants()
    bm.free(1)
    bm.free(2)
    assert bm.num_free == 8
    bm.check_invariants()


def test_watermark_blocks_admission():
    bm = BlockManager(num_blocks=100, block_size=16, watermark=0.05)
    assert bm.can_allocate(16 * 95)
    assert not bm.can_allocate(16 * 96)


def test_random_ops_never_leak():
    rng = random.Random(0)
    bm = BlockManager(num_blocks=64, block_size=4, watermark=0)
    live: dict[int, int] = {}  # seq -> num tokens
    nxt = 0
    for _ in range(3000):
        op = rng.random()
        if op < 0.25 and bm.can_allocate(n := rng.randint(1, 12)):
            bm.allocate(nxt, n)
            live[nxt] = n
            nxt += 1
        elif op < 0.4 and live:
            parent = rng.choice(list(live))
            bm.fork(parent, nxt)
            live[nxt] = live[parent]
            nxt += 1
        elif op < 0.8 and live:
            s = rng.choice(list(live))
            if bm.can_append_slot(s, live[s] + 1):
                bm.append_slot(s, live[s] + 1)
                live[s] += 1
        elif live:
            s = rng.choice(list(live))
            bm.free(s)
            del live[s]
        bm.check_invariants()
    for s in list(live):
        bm.free(s)
    assert bm.num_free == 64
    bm.check_invariants()
