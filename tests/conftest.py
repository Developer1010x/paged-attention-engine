import pytest
import torch

from paged_engine.model import GPT2, GPT2Config

TINY = GPT2Config(vocab_size=97, n_positions=256, n_embd=64, n_layer=2, n_head=4)


@pytest.fixture(scope="session")
def tiny_model() -> GPT2:
    """Randomly initialised 2-layer GPT-2: exercises every code path without downloading weights."""
    torch.manual_seed(0)
    model = GPT2(TINY).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0.0, 0.02)  # GPT-2's init scale: keeps logits soft enough to sample
    return model


@pytest.fixture(scope="session")
def gpt2():
    from paged_engine.model import load_gpt2

    return load_gpt2("cpu")
