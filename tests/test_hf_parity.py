"""Parity with Hugging Face transformers on the real GPT-2 small weights.

Marked `hf`: needs a ~550 MB download from the Hugging Face Hub on first run.
"""

import pytest
import torch

from paged_engine.engine import LLMEngine
from paged_engine.paged_attention import AttentionMetadata
from paged_engine.sequence import SamplingParams

pytestmark = pytest.mark.hf

PROMPTS = [
    "The capital of France is",
    "In a shocking finding, scientists discovered a herd of unicorns",
    "def fibonacci(n):",
    "Paging lets an operating system",
    "Kubernetes is",
]


@pytest.fixture(scope="module")
def hf_model():
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()


@pytest.fixture(scope="module")
def tok():
    from paged_engine.model import load_tokenizer

    return load_tokenizer()


def test_logits_match_transformers(gpt2, hf_model, tok):
    ids = tok.encode(PROMPTS[1]).ids
    n = len(ids)
    caches = gpt2.allocate_kv_cache(1, n, "cpu")
    meta = AttentionMetadata(
        slot_mapping=torch.arange(n),
        block_tables=torch.zeros(1, 1, dtype=torch.long),
        context_lens=[n],
        query_lens=[n],
        block_size=n,
    )
    ours = gpt2(torch.tensor(ids), torch.arange(n), caches, meta)
    with torch.no_grad():
        theirs = hf_model(torch.tensor([ids])).logits[0]
    torch.testing.assert_close(ours, theirs, atol=1e-3, rtol=1e-4)


def test_greedy_generation_matches_hf_generate(gpt2, hf_model, tok):
    max_new = 32
    prompts = [tok.encode(p).ids for p in PROMPTS]
    # small blocks + few of them: forces block-table growth, mixed batches and preemption
    eng = LLMEngine(gpt2, num_blocks=24, block_size=8, max_num_seqs=5, watermark=0)
    ours = eng.generate(prompts, SamplingParams(max_tokens=max_new, ignore_eos=True))
    assert eng.scheduler.num_preemptions > 0
    for ids, out in zip(prompts, ours, strict=True):
        with torch.no_grad():
            ref = hf_model.generate(
                torch.tensor([ids]),
                attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=50256,
            )[0, len(ids) :].tolist()
        # HF stops at <|endoftext|>; we ignore EOS, so compare up to HF's stop point
        assert len(ref) == max_new or ref[-1] == 50256
        assert out[0][: len(ref)] == ref, tok.decode(ids)
