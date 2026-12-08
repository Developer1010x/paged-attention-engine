"""Static batching + contiguous KV  vs  paged KV + continuous batching, same KV budget.

Synthetic workload: prompt and output lengths drawn uniformly, Poisson arrivals
(or everything at t=0 for an offline / max-throughput run). Prompts are random
token ids; EOS is ignored so each request generates exactly its output length.

Usage:
    uv run python bench/run_bench.py --rates 0,2 --num-requests 40
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from paged_engine.engine import LLMEngine
from paged_engine.model import load_gpt2
from paged_engine.sequence import SamplingParams
from paged_engine.static_engine import StaticBatchEngine, StaticRequest


@dataclass
class Job:
    rid: str
    prompt: list[int]
    out_len: int
    arrival: float  # seconds after start


def make_workload(n, rate, pmin, pmax, omin, omax, seed) -> list[Job]:
    rng = random.Random(seed)
    t, jobs = 0.0, []
    for i in range(n):
        if rate > 0:
            t += rng.expovariate(rate)
        prompt = [rng.randrange(50000) for _ in range(rng.randint(pmin, pmax))]
        jobs.append(Job(f"r{i}", prompt, rng.randint(omin, omax), t))
    return jobs


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


class MemTracker:
    """Time-weighted (per engine step) breakdown of the KV pool, as % of total slots."""

    def __init__(self, pool_slots: int) -> None:
        self.pool = pool_slots
        self.sums = {"token_states": 0.0, "reserved": 0.0, "internal_frag": 0.0, "unused": 0.0}
        self.n = 0
        self.util_of_allocated = 0.0
        self.peak_seqs = 0
        self.batch_sum = 0

    def record(self, token_states, reserved, internal, seqs):
        self.n += 1
        self.sums["token_states"] += token_states / self.pool
        self.sums["reserved"] += reserved / self.pool
        self.sums["internal_frag"] += internal / self.pool
        self.sums["unused"] += (self.pool - token_states - reserved - internal) / self.pool
        alloc = token_states + reserved + internal
        self.util_of_allocated += token_states / alloc if alloc else 0.0
        self.peak_seqs = max(self.peak_seqs, seqs)
        self.batch_sum += seqs

    def summary(self):
        n = max(self.n, 1)
        out = {k: 100 * v / n for k, v in self.sums.items()}
        out["util_of_allocated"] = 100 * self.util_of_allocated / n
        out["avg_batch"] = self.batch_sum / n
        out["peak_batch"] = self.peak_seqs
        return out


def _wait_until(t_abs):
    d = t_abs - time.monotonic()
    if d > 0:
        time.sleep(d)


def run_paged(model, jobs, kv_tokens, block_size, max_num_seqs):
    eng = LLMEngine(
        model,
        num_blocks=kv_tokens // block_size,
        block_size=block_size,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=4096,
    )
    mem = MemTracker(kv_tokens)
    t0 = time.monotonic()
    pending = list(jobs)
    while pending or eng.has_unfinished():
        now = time.monotonic() - t0
        while pending and pending[0].arrival <= now:
            j = pending.pop(0)
            eng.add_request(
                j.rid,
                j.prompt,
                SamplingParams(max_tokens=j.out_len, ignore_eos=True),
                arrival_time=t0 + j.arrival,
            )
        if not eng.has_unfinished():
            _wait_until(t0 + pending[0].arrival)
            continue
        eng.step()
        live = eng.live_tokens()
        allocated = eng.bm.allocator.num_used * block_size
        mem.record(live, 0, allocated - live, eng.num_running)
    end = max(r.finish_time for r in eng.requests.values())
    lat = [
        (r.finish_time - r.arrival_time, r.first_token_time - r.arrival_time, r.params.max_tokens)
        for r in eng.requests.values()
    ]
    return end - t0, lat, mem.summary(), eng.stats.steps, eng.scheduler.num_preemptions


def run_static(model, jobs, kv_tokens, max_len):
    B = kv_tokens // max_len
    eng = StaticBatchEngine(model, batch_size=B, max_len=max_len)
    mem = MemTracker(kv_tokens)
    t0 = time.monotonic()
    pending = list(jobs)
    done: list[StaticRequest] = []

    def on_step(batch, ctx):
        tok = res = internal = 0
        live_seqs = 0
        for r, c in zip(batch, ctx, strict=True):
            target = len(r.prompt_ids) + r.max_tokens
            if len(r.output_ids) < r.max_tokens:  # still generating
                live_seqs += 1
                tok += c
                res += target - c
                internal += max_len - target
            else:  # finished but its slot stays held until the batch drains
                internal += max_len
        mem.record(tok, res, internal, live_seqs)

    while pending:
        now = time.monotonic() - t0
        if pending[0].arrival > now:
            _wait_until(t0 + pending[0].arrival)
            now = time.monotonic() - t0
        batch = []
        while pending and pending[0].arrival <= now and len(batch) < B:
            j = pending.pop(0)
            batch.append(StaticRequest(j.rid, j.prompt, j.out_len, t0 + j.arrival))
        eng.run_batch(batch, on_step=on_step)
        done.extend(batch)
    end = max(r.finish_time for r in done)
    lat = [(r.finish_time - r.arrival_time, r.first_token_time - r.arrival_time, r.max_tokens) for r in done]
    return end - t0, lat, mem.summary(), eng.steps, 0


def summarise(name, makespan, lat, mem, steps, preempt):
    e2e = [x[0] for x in lat]
    ttft = [x[1] for x in lat]
    gen = sum(x[2] for x in lat)
    return {
        "system": name,
        "requests": len(lat),
        "generated_tokens": gen,
        "makespan_s": makespan,
        "throughput_tok_s": gen / makespan,
        "throughput_req_s": len(lat) / makespan,
        "e2e_p50_s": pct(e2e, 50),
        "e2e_p99_s": pct(e2e, 99),
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p99_s": pct(ttft, 99),
        "norm_latency_s_per_tok": statistics.mean(x[0] / x[2] for x in lat),
        "engine_steps": steps,
        "preemptions": preempt,
        **{f"kv_{k}": v for k, v in mem.items()},
    }


def low_power_mode() -> str:
    try:
        out = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "lowpowermode" in line:
                return "on" if line.split()[-1] == "1" else "off"
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--num-requests", type=int, default=40)
    ap.add_argument("--rates", default="0,2", help="comma list of req/s; 0 = all arrive at t=0")
    ap.add_argument("--kv-tokens", type=int, default=2048, help="KV budget in token slots, both systems")
    ap.add_argument("--max-len", type=int, default=256, help="static baseline per-slot reservation")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--prompt-len", default="16,64")
    ap.add_argument("--output-len", default="16,192")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bench/results")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    pmin, pmax = map(int, a.prompt_len.split(","))
    omin, omax = map(int, a.output_len.split(","))
    assert pmax + omax <= a.max_len
    model = load_gpt2(a.device)
    bytes_per_tok = model.cfg.kv_bytes_per_token(model.wte.weight.dtype)

    # warm-up both code paths (first-call allocations, kernel selection)
    warm = make_workload(4, 0, 8, 32, 4, 8, seed=999)
    run_paged(model, warm, a.kv_tokens, a.block_size, a.max_num_seqs)
    run_static(model, warm, a.kv_tokens, a.max_len)

    env = {
        "device": a.device,
        "torch": torch.__version__,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "low_power_mode": low_power_mode(),
        "torch_threads": torch.get_num_threads(),
        "kv_tokens": a.kv_tokens,
        "kv_bytes": a.kv_tokens * bytes_per_tok,
        "static_batch_size": a.kv_tokens // a.max_len,
        "static_max_len": a.max_len,
        "paged_num_blocks": a.kv_tokens // a.block_size,
        "block_size": a.block_size,
        "num_requests": a.num_requests,
        "prompt_len": [pmin, pmax],
        "output_len": [omin, omax],
        "seed": a.seed,
    }
    print(json.dumps(env, indent=2))
    results = []
    for rate in (float(r) for r in a.rates.split(",")):
        jobs = make_workload(a.num_requests, rate, pmin, pmax, omin, omax, a.seed)
        for name, fn in (
            ("static+contiguous", lambda j=jobs: run_static(model, j, a.kv_tokens, a.max_len)),
            (
                "paged+continuous",
                lambda j=jobs: run_paged(model, j, a.kv_tokens, a.block_size, a.max_num_seqs),
            ),
        ):
            r = summarise(name, *fn())
            r["rate_req_s"] = rate
            results.append(r)
            print(
                f"rate={rate:g} {name:18s} {r['throughput_tok_s']:7.1f} tok/s  "
                f"p50 {r['e2e_p50_s']:6.2f}s  p99 {r['e2e_p99_s']:6.2f}s  "
                f"KV token-states {r['kv_token_states']:5.1f}%  util-of-allocated "
                f"{r['kv_util_of_allocated']:5.1f}%  avg batch {r['kv_avg_batch']:.1f}  "
                f"preempt {r['preemptions']}",
                flush=True,
            )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"env": env, "results": results}, indent=2))
    lines = [
        "| rate (req/s) | system | throughput (tok/s) | e2e p50 (s) | e2e p99 (s) | TTFT p50 (s) "
        "| norm. latency (s/tok) | avg batch | KV: token states | KV: reserved | KV: internal frag "
        "| KV: unused | util. of allocated | preemptions |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        rate = "all at t=0" if r["rate_req_s"] == 0 else f"{r['rate_req_s']:g}"
        lines.append(
            f"| {rate} | {r['system']} | {r['throughput_tok_s']:.1f} | {r['e2e_p50_s']:.2f} "
            f"| {r['e2e_p99_s']:.2f} | {r['ttft_p50_s']:.2f} | {r['norm_latency_s_per_tok']:.3f} "
            f"| {r['kv_avg_batch']:.1f} | {r['kv_token_states']:.1f}% | {r['kv_reserved']:.1f}% "
            f"| {r['kv_internal_frag']:.1f}% | {r['kv_unused']:.1f}% "
            f"| {r['kv_util_of_allocated']:.1f}% | {r['preemptions']} |"
        )
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
