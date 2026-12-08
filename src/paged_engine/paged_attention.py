"""Reference PagedAttention in plain PyTorch.

Physical layout, per layer:
    k_cache, v_cache: [num_blocks, block_size, num_heads, head_dim]

A sequence's logical token i lives in physical block block_table[i // block_size]
at offset i % block_size. The flat "slot" index of that token is
    slot = block_table[i // block_size] * block_size + i % block_size
which lets us treat the pool as a flat [num_blocks * block_size, H, D] array for writes.

The real vLLM kernel (CUDA) fuses the gather into the attention loop so K/V are
read block-by-block from HBM without materialising a contiguous copy. Here we
materialise the gather with fancy indexing; the maths and the memory layout are
the same, the kernel-level performance is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttentionMetadata:
    """Everything the attention op needs about one batched forward step.

    Sequences are laid out back to back in the flattened token dimension.
    Sequence s owns tokens [query_start[s], query_start[s] + query_lens[s]).
    """

    slot_mapping: torch.Tensor  # [T] long: where to write each token's K/V
    block_tables: torch.Tensor  # [B, max_blocks] long, padded with 0
    context_lens: list[int]  # [B] tokens in cache for seq s *after* this step's write
    query_lens: list[int]  # [B] tokens being computed for seq s this step
    block_size: int

    def __post_init__(self) -> None:
        starts, acc = [], 0
        for n in self.query_lens:
            starts.append(acc)
            acc += n
        self.query_start = starts
        self.num_tokens = acc
        dev = self.block_tables.device
        self.decode_seqs = [s for s, n in enumerate(self.query_lens) if n == 1]
        self.prefill_seqs = [s for s, n in enumerate(self.query_lens) if n > 1]
        self._decode_rows = torch.tensor(
            [self.query_start[s] for s in self.decode_seqs], dtype=torch.long, device=dev
        )
        self._decode_seq_idx = torch.tensor(self.decode_seqs, dtype=torch.long, device=dev)
        self._decode_ctx = torch.tensor(
            [self.context_lens[s] for s in self.decode_seqs], dtype=torch.long, device=dev
        )


def write_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Scatter new K/V ([T, H, D]) into their physical slots, in place."""
    _, _, H, D = k_cache.shape
    k_cache.view(-1, H, D)[slot_mapping] = k
    v_cache.view(-1, H, D)[slot_mapping] = v


def gather_context(cache: torch.Tensor, block_table: torch.Tensor, ctx_len: int) -> torch.Tensor:
    """Materialise one sequence's logical K (or V) as [ctx_len, H, D] via its block table."""
    block_size = cache.shape[1]
    nblocks = -(-ctx_len // block_size)
    blocks = cache[block_table[:nblocks]]  # [nblocks, block_size, H, D]
    return blocks.reshape(-1, *cache.shape[2:])[:ctx_len]


def paged_attention(
    q: torch.Tensor,  # [T, H, D]
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    meta: AttentionMetadata,
) -> torch.Tensor:
    """Causal multi-head attention where each sequence's K/V are read through its block table."""
    T, H, D = q.shape
    out = torch.empty_like(q)
    block_size = k_cache.shape[1]

    # Decode tokens (one query per sequence): batch them into one padded SDPA call.
    if meta.decode_seqs:
        b = len(meta.decode_seqs)
        max_ctx = max(meta.context_lens[s] for s in meta.decode_seqs)
        nb = -(-max_ctx // block_size)
        bt = meta.block_tables[meta._decode_seq_idx, :nb]  # [b, nb]
        L = nb * block_size
        K = k_cache[bt].reshape(b, L, H, D).transpose(1, 2)  # [b, H, L, D]
        V = v_cache[bt].reshape(b, L, H, D).transpose(1, 2)
        Q = q[meta._decode_rows].unsqueeze(2)  # [b, H, 1, D]
        pos = torch.arange(L, device=q.device)
        mask = (pos[None, :] < meta._decode_ctx[:, None])[:, None, None, :]  # [b,1,1,L]
        o = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask)  # [b, H, 1, D]
        out[meta._decode_rows] = o.squeeze(2)

    # Prefill (or recompute) chunks: one SDPA call per sequence.
    for s in meta.prefill_seqs:
        start, n, ctx = meta.query_start[s], meta.query_lens[s], meta.context_lens[s]
        K = gather_context(k_cache, meta.block_tables[s], ctx).transpose(0, 1)  # [H, ctx, D]
        V = gather_context(v_cache, meta.block_tables[s], ctx).transpose(0, 1)
        Q = q[start : start + n].transpose(0, 1)  # [H, n, D]
        if n == ctx:
            o = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        else:
            # query i sits at absolute position ctx - n + i and may see keys j <= that
            qpos = torch.arange(ctx - n, ctx, device=q.device)[:, None]
            kpos = torch.arange(ctx, device=q.device)[None, :]
            o = F.scaled_dot_product_attention(Q, K, V, attn_mask=kpos <= qpos)
        out[start : start + n] = o.transpose(0, 1)
    return out


def contiguous_attention(
    q: torch.Tensor,  # [B, H, n, D] queries for the last n positions
    k: torch.Tensor,  # [B, H, L, D] contiguous cache
    v: torch.Tensor,
    context_lens: list[int],
) -> torch.Tensor:
    """Textbook attention over a contiguous, max-length-padded KV cache (the baseline)."""
    B, H, n, D = q.shape
    outs = []
    for b in range(B):
        ctx = context_lens[b]
        scores = q[b] @ k[b, :, :ctx].transpose(-1, -2) / D**0.5  # [H, n, ctx]
        qpos = torch.arange(ctx - n, ctx, device=q.device)[:, None]
        kpos = torch.arange(ctx, device=q.device)[None, :]
        scores = scores.masked_fill(kpos > qpos, float("-inf"))
        outs.append(torch.softmax(scores, dim=-1) @ v[b, :, :ctx])
    return torch.stack(outs)
