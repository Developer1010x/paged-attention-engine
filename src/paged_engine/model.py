"""GPT-2 small, written from scratch, with a pluggable block-based KV cache.

The model never owns its KV cache. Each forward call receives a flat batch of
tokens (prefill and decode tokens from many sequences mixed together) plus an
`AttentionMetadata` object describing where each token's K/V must be written
(`slot_mapping`) and which physical blocks each sequence can read
(`block_tables`). That is the interface vLLM's paper describes: the model is
oblivious to whether memory is paged or contiguous.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .paged_attention import AttentionMetadata, paged_attention, write_kv

HF_REPO = "openai-community/gpt2"


@dataclass(frozen=True)
class GPT2Config:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def kv_bytes_per_token(self, dtype: torch.dtype = torch.float32) -> int:
        """Bytes of KV cache one token occupies across all layers (K and V)."""
        elem = torch.tensor([], dtype=dtype).element_size()
        return 2 * self.n_layer * self.n_embd * elem


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        self.cfg = cfg
        e = cfg.n_embd
        self.ln_1 = nn.LayerNorm(e, eps=cfg.layer_norm_epsilon)
        self.c_attn = nn.Linear(e, 3 * e)
        self.c_proj = nn.Linear(e, e)
        self.ln_2 = nn.LayerNorm(e, eps=cfg.layer_norm_epsilon)
        self.c_fc = nn.Linear(e, 4 * e)
        self.mlp_proj = nn.Linear(4 * e, e)

    def forward(
        self,
        x: torch.Tensor,  # [T, E]
        k_cache: torch.Tensor,  # [num_blocks, block_size, H, D]
        v_cache: torch.Tensor,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        T = x.shape[0]
        H, D = self.cfg.n_head, self.cfg.head_dim
        q, k, v = self.c_attn(self.ln_1(x)).split(self.cfg.n_embd, dim=-1)
        q = q.view(T, H, D)
        k = k.view(T, H, D)
        v = v.view(T, H, D)
        # 1) scatter this step's K/V into their physical slots
        write_kv(k, v, k_cache, v_cache, meta.slot_mapping)
        # 2) attend over each sequence's whole context, gathered via its block table
        attn = paged_attention(q, k_cache, v_cache, meta)
        x = x + self.c_proj(attn.reshape(T, self.cfg.n_embd))
        h = F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh")
        return x + self.mlp_proj(h)


class GPT2(nn.Module):
    def __init__(self, cfg: GPT2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,  # [T]
        positions: torch.Tensor,  # [T]
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
        meta: AttentionMetadata,
        logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns logits for `logits_indices` rows only (default: every token).

        In serving we only need logits for the last token of each sequence, so
        computing the 50257-wide LM head for every prefill token would be waste.
        """
        x = self.wte(input_ids) + self.wpe(positions)
        for layer, (kc, vc) in zip(self.h, kv_caches, strict=True):
            x = layer(x, kc, vc, meta)
        if logits_indices is not None:
            x = x[logits_indices]
        x = self.ln_f(x)
        return x @ self.wte.weight.T  # weight tying, as in GPT-2

    def allocate_kv_cache(
        self, num_blocks: int, block_size: int, device: torch.device | str
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """One (K, V) pair of physical block pools per layer."""
        shape = (num_blocks, block_size, self.cfg.n_head, self.cfg.head_dim)
        dtype = self.wte.weight.dtype
        return [
            (torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
            for _ in range(self.cfg.n_layer)
        ]


def _hf_files(repo: str) -> tuple[str, str]:
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(repo, "model.safetensors")
    config = hf_hub_download(repo, "config.json")
    return weights, config


def load_gpt2(device: torch.device | str = "cpu", repo: str = HF_REPO) -> GPT2:
    """Download (or reuse the HF cache) and map GPT-2-family weights into our module.

    Any checkpoint with GPT-2's layout works (gpt2, gpt2-medium, distilgpt2, ...).

    HF's GPT-2 uses `Conv1D` layers, which store weights as [in, out]; nn.Linear
    stores [out, in], so every projection matrix is transposed on load.
    """
    from safetensors.torch import load_file

    weights_path, config_path = _hf_files(repo)
    with open(config_path) as f:
        raw = json.load(f)
    cfg = GPT2Config(
        vocab_size=raw["vocab_size"],
        n_positions=raw["n_positions"],
        n_embd=raw["n_embd"],
        n_layer=raw["n_layer"],
        n_head=raw["n_head"],
        layer_norm_epsilon=raw["layer_norm_epsilon"],
    )
    sd = load_file(weights_path)
    model = GPT2(cfg)
    ours: dict[str, torch.Tensor] = {
        "wte.weight": sd["wte.weight"],
        "wpe.weight": sd["wpe.weight"],
        "ln_f.weight": sd["ln_f.weight"],
        "ln_f.bias": sd["ln_f.bias"],
    }
    rename = {
        "ln_1": "ln_1",
        "ln_2": "ln_2",
        "attn.c_attn": "c_attn",
        "attn.c_proj": "c_proj",
        "mlp.c_fc": "c_fc",
        "mlp.c_proj": "mlp_proj",
    }
    for i in range(cfg.n_layer):
        for src, dst in rename.items():
            w = sd[f"h.{i}.{src}.weight"]
            if src.startswith(("attn", "mlp")):
                w = w.t().contiguous()  # Conv1D [in, out] -> Linear [out, in]
            ours[f"h.{i}.{dst}.weight"] = w
            ours[f"h.{i}.{dst}.bias"] = sd[f"h.{i}.{src}.bias"]
    model.load_state_dict(ours, strict=True)
    return model.to(device).eval()


def load_tokenizer(repo: str = HF_REPO):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = ["GPT2", "GPT2Config", "load_gpt2", "load_tokenizer", "num_params"]
