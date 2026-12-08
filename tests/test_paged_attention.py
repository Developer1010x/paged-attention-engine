import torch

from paged_engine.paged_attention import (
    AttentionMetadata,
    contiguous_attention,
    paged_attention,
    write_kv,
)


def _scatter(seqs_k, seqs_v, block_size, num_blocks, H, D, gen):
    """Put each sequence's K/V into randomly permuted (non-contiguous) physical blocks."""
    kc = torch.zeros(num_blocks, block_size, H, D)
    vc = torch.zeros(num_blocks, block_size, H, D)
    perm = torch.randperm(num_blocks, generator=gen).tolist()
    tables = []
    for k, v in zip(seqs_k, seqs_v, strict=True):
        n = k.shape[0]
        nb = -(-n // block_size)
        table = [perm.pop() for _ in range(nb)]
        slots = torch.tensor([table[p // block_size] * block_size + p % block_size for p in range(n)])
        write_kv(k, v, kc, vc, slots)
        tables.append(table)
    width = max(len(t) for t in tables)
    bt = torch.zeros(len(tables), width, dtype=torch.long)
    for i, t in enumerate(tables):
        bt[i, : len(t)] = torch.tensor(t)
    return kc, vc, bt


def test_paged_equals_contiguous_mixed_batch():
    gen = torch.Generator().manual_seed(0)
    H, D, bs = 4, 16, 8
    ctx_lens = [1, 7, 8, 9, 33, 50]
    q_lens = [1, 1, 8, 1, 5, 50]  # decode rows, a full prefill, a partial (recompute-like) chunk
    ks = [torch.randn(n, H, D, generator=gen) for n in ctx_lens]
    vs = [torch.randn(n, H, D, generator=gen) for n in ctx_lens]
    kc, vc, bt = _scatter(ks, vs, bs, 64, H, D, gen)
    qs = [torch.randn(n, H, D, generator=gen) for n in q_lens]
    meta = AttentionMetadata(
        slot_mapping=torch.zeros(sum(q_lens), dtype=torch.long),
        block_tables=bt,
        context_lens=ctx_lens,
        query_lens=q_lens,
        block_size=bs,
    )
    out = paged_attention(torch.cat(qs), kc, vc, meta)

    # reference: dense, max-length padded contiguous cache
    L = max(ctx_lens)
    K = torch.zeros(len(ks), H, L, D)
    V = torch.zeros(len(ks), H, L, D)
    for i, (k, v) in enumerate(zip(ks, vs, strict=True)):
        K[i, :, : k.shape[0]] = k.transpose(0, 1)
        V[i, :, : v.shape[0]] = v.transpose(0, 1)
    start = 0
    for i, n in enumerate(q_lens):
        ref = contiguous_attention(qs[i].transpose(0, 1)[None], K[i : i + 1], V[i : i + 1], [ctx_lens[i]])[
            0
        ].transpose(0, 1)
        torch.testing.assert_close(out[start : start + n], ref, atol=1e-5, rtol=1e-5)
        start += n


def test_write_kv_targets_only_given_slots():
    kc = torch.zeros(4, 2, 1, 1)
    vc = torch.zeros(4, 2, 1, 1)
    k = torch.tensor([1.0, 2.0]).view(2, 1, 1)
    write_kv(k, -k, kc, vc, torch.tensor([5, 0]))
    assert kc.view(-1).tolist() == [2, 0, 0, 0, 0, 1, 0, 0]
    assert vc.view(-1).tolist() == [-2, 0, 0, 0, 0, -1, 0, 0]
