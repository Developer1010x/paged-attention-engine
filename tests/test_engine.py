import random

import torch

from paged_engine.engine import LLMEngine
from paged_engine.paged_attention import AttentionMetadata
from paged_engine.sequence import SamplingParams


def reference_greedy(model, prompt, max_tokens):
    """No KV reuse at all: re-run the whole sequence every step (slow but obviously correct)."""
    ids = list(prompt)
    for _ in range(max_tokens):
        n = len(ids)
        caches = model.allocate_kv_cache(1, n, "cpu")
        meta = AttentionMetadata(
            slot_mapping=torch.arange(n),
            block_tables=torch.zeros(1, 1, dtype=torch.long),
            context_lens=[n],
            query_lens=[n],
            block_size=n,
        )
        logits = model(torch.tensor(ids), torch.arange(n), caches, meta)
        ids.append(int(logits[-1].argmax()))
    return ids[len(prompt) :]


def _prompts(k, seed=0, lo=3, hi=40, vocab=97):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(rng.randint(lo, hi))] for _ in range(k)]


GREEDY = SamplingParams(max_tokens=24, ignore_eos=True)


def test_continuous_batching_matches_reference(tiny_model):
    prompts = _prompts(6)
    eng = LLMEngine(tiny_model, num_blocks=64, block_size=4, max_num_seqs=8)
    outs = eng.generate(prompts, GREEDY)
    for p, o in zip(prompts, outs, strict=True):
        assert o[0] == reference_greedy(tiny_model, p, 24)
    assert eng.bm.num_free == 64  # every block returned
    eng.bm.check_invariants()


def test_new_requests_join_running_batch(tiny_model):
    eng = LLMEngine(tiny_model, num_blocks=64, block_size=4, max_num_seqs=8)
    a, b = _prompts(2, seed=1)
    eng.add_request("a", a, GREEDY)
    for _ in range(5):
        eng.step()
    eng.add_request("b", b, GREEDY)
    eng.step()  # b's prefill rides along with a's decode in the same iteration
    assert eng.num_running == 2
    assert len(eng.requests["a"].seqs[0].output_ids) == 6
    assert len(eng.requests["b"].seqs[0].output_ids) == 1
    while eng.has_unfinished():
        eng.step()
    assert eng.requests["a"].seqs[0].output_ids == reference_greedy(tiny_model, a, 24)
    assert eng.requests["b"].seqs[0].output_ids == reference_greedy(tiny_model, b, 24)


def test_preemption_by_recompute_preserves_outputs(tiny_model):
    prompts = _prompts(8, seed=2, lo=10, hi=20)
    # 8 seqs * up to (20+24)/4 = 11 blocks each would need ~88 blocks; give it 30
    eng = LLMEngine(tiny_model, num_blocks=30, block_size=4, max_num_seqs=8, watermark=0)
    outs = eng.generate(prompts, GREEDY)
    assert eng.scheduler.num_preemptions > 0, "test should force preemption"
    assert any(s.num_preemptions for r in eng.requests.values() for s in r.seqs)
    for p, o in zip(prompts, outs, strict=True):
        assert o[0] == reference_greedy(tiny_model, p, 24)
    assert eng.bm.num_free == 30
    eng.bm.check_invariants()


def test_parallel_sampling_shares_prompt_blocks_and_cows(tiny_model):
    prompt = _prompts(1, seed=3, lo=10, hi=10)[0]  # 10 tokens, block_size 4 -> last block half full
    eng = LLMEngine(tiny_model, num_blocks=64, block_size=4, watermark=0)
    params = SamplingParams(max_tokens=12, temperature=1.0, n=4, seed=123, ignore_eos=True)
    eng.add_request("r", prompt, params)
    eng.step()  # prefill + fork
    req = eng.requests["r"]
    assert len(req.seqs) == 4
    tables = [eng.bm.tables[s.seq_id] for s in req.seqs]
    assert all(t == tables[0] for t in tables)  # all 4 share the 3 prompt blocks
    assert eng.bm.allocator.num_used == 3
    assert all(eng.bm.allocator.refcount(b) == 4 for b in tables[0])
    eng.step()  # each sample writes into the shared half-full block -> COW for 3 of them
    tables = [eng.bm.tables[s.seq_id] for s in req.seqs]
    assert len({t[0] for t in tables}) == 1  # full prefix blocks still shared
    assert len({t[2] for t in tables}) == 4  # last block copied per sample
    eng.bm.check_invariants()
    while eng.has_unfinished():
        eng.step()
    assert eng.bm.num_free == 64

    # COW correctness: each sample equals an independent n=1 run with the same RNG stream
    samples = [s.output_ids for s in req.seqs]
    for i, out in enumerate(samples):
        solo = LLMEngine(tiny_model, num_blocks=64, block_size=4)
        p = SamplingParams(max_tokens=12, temperature=1.0, n=1, seed=123 + i, ignore_eos=True)
        assert solo.generate([prompt], p)[0][0] == out
    assert len({tuple(s) for s in samples}) > 1  # they really diverged


def test_greedy_parallel_samples_identical(tiny_model):
    prompt = _prompts(1, seed=4)[0]
    eng = LLMEngine(tiny_model, num_blocks=64, block_size=4)
    outs = eng.generate([prompt], SamplingParams(max_tokens=10, n=3, ignore_eos=True))[0]
    assert outs[0] == outs[1] == outs[2] == reference_greedy(tiny_model, prompt, 10)


def test_rejects_requests_that_can_never_fit(tiny_model):
    eng = LLMEngine(tiny_model, num_blocks=4, block_size=4)
    try:
        eng.add_request("x", [1] * 10, SamplingParams(max_tokens=10))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_static_baseline_matches_reference(tiny_model):
    from paged_engine.static_engine import StaticBatchEngine, StaticRequest

    prompts = _prompts(3, seed=5)
    eng = StaticBatchEngine(tiny_model, batch_size=4, max_len=80)
    batch = [StaticRequest(f"s{i}", p, 8 + 4 * i, 0.0) for i, p in enumerate(prompts)]
    eng.run_batch(batch)
    for r in batch:
        assert r.output_ids == reference_greedy(tiny_model, r.prompt_ids, r.max_tokens)
