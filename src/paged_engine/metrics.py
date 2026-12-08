"""Minimal Prometheus text-format (v0.0.4) exposition, no client library needed.

Metric names mirror vLLM's v1 metrics (vllm/v1/metrics/loggers.py) with the
`vllm:` prefix swapped for `paged_engine:`, so existing vLLM dashboards and
alert rules port across by changing the prefix.
"""

from __future__ import annotations

import bisect
import math
import threading

PREFIX = "paged_engine:"

# Latency buckets in seconds (our own choice; CPU inference is slower than GPU,
# so the upper end stretches further than a GPU server would need).
TTFT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0)
ITL_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.5)
E2E_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0)


def _fmt(v: float) -> str:
    if v == math.inf:
        return "+Inf"
    if float(v).is_integer():
        return str(int(v))
    return repr(float(v))


def _labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    esc = {k: v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") for k, v in labels.items()}
    return "{" + ",".join(f'{k}="{v}"' for k, v in esc.items()) + "}"


class Histogram:
    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets = tuple(sorted(buckets))
        self.counts = [0] * (len(self.buckets) + 1)  # last = +Inf
        self.sum = 0.0
        self.count = 0
        self._lock = threading.Lock()

    def observe(self, v: float) -> None:
        with self._lock:
            self.counts[bisect.bisect_left(self.buckets, v)] += 1
            self.sum += v
            self.count += 1

    def render(self, name: str, labels: dict[str, str]) -> list[str]:
        with self._lock:
            lines, acc = [], 0
            for le, c in zip((*self.buckets, math.inf), self.counts, strict=True):
                acc += c
                lines.append(f"{name}_bucket{_labels({**labels, 'le': _fmt(le)})} {acc}")
            lines.append(f"{name}_sum{_labels(labels)} {_fmt(self.sum)}")
            lines.append(f"{name}_count{_labels(labels)} {self.count}")
            return lines


class ServerMetrics:
    """Holds histograms fed from engine stats; renders the /metrics payload."""

    def __init__(self, model_name: str) -> None:
        self.labels = {"model_name": model_name}
        self.ttft = Histogram(TTFT_BUCKETS)
        self.itl = Histogram(ITL_BUCKETS)
        self.e2e = Histogram(E2E_BUCKETS)

    def drain(self, stats) -> None:
        """Move raw observations out of EngineStats (keeps server memory bounded)."""
        for src, h in ((stats.ttft, self.ttft), (stats.itl, self.itl), (stats.e2e, self.e2e)):
            for v in src:
                h.observe(v)
            src.clear()

    def render(
        self,
        *,
        running: int,
        waiting: int,
        kv_usage: float,
        num_blocks: int,
        block_size: int,
        stats,
    ) -> str:
        lb = self.labels
        out: list[str] = []

        def metric(name: str, kind: str, help_: str, samples: list[str]) -> None:
            full = PREFIX + name
            out.append(f"# HELP {full} {help_}")
            out.append(f"# TYPE {full} {kind}")
            out.extend(s.replace("{NAME}", full) for s in samples)

        metric(
            "num_requests_running",
            "gauge",
            "Number of requests in the running batch.",
            [f"{{NAME}}{_labels(lb)} {running}"],
        )
        metric(
            "num_requests_waiting",
            "gauge",
            "Number of requests waiting (incl. preempted).",
            [f"{{NAME}}{_labels(lb)} {waiting}"],
        )
        metric(
            "kv_cache_usage_perc",
            "gauge",
            "Fraction of KV cache blocks in use (0-1).",
            [f"{{NAME}}{_labels(lb)} {_fmt(kv_usage)}"],
        )
        metric(
            "num_kv_blocks",
            "gauge",
            "Total physical KV cache blocks.",
            [f"{{NAME}}{_labels(lb)} {num_blocks}"],
        )
        metric(
            "kv_block_size", "gauge", "Tokens per KV cache block.", [f"{{NAME}}{_labels(lb)} {block_size}"]
        )
        metric(
            "num_preemptions_total",
            "counter",
            "Cumulative preemptions (recompute).",
            [f"{{NAME}}{_labels(lb)} {stats.preemptions}"],
        )
        metric(
            "prompt_tokens_total",
            "counter",
            "Prefill tokens processed.",
            [f"{{NAME}}{_labels(lb)} {stats.prompt_tokens}"],
        )
        metric(
            "generation_tokens_total",
            "counter",
            "Generated tokens.",
            [f"{{NAME}}{_labels(lb)} {stats.generation_tokens}"],
        )
        reasons = dict.fromkeys(("stop", "length"), 0) | stats.finished_reasons
        metric(
            "request_success_total",
            "counter",
            "Finished requests by finish reason.",
            [f"{{NAME}}{_labels({**lb, 'finished_reason': r})} {n}" for r, n in sorted(reasons.items())],
        )
        for name, h, help_ in (
            ("time_to_first_token_seconds", self.ttft, "Time to first token."),
            ("inter_token_latency_seconds", self.itl, "Latency between consecutive output tokens."),
            ("e2e_request_latency_seconds", self.e2e, "End-to-end request latency."),
        ):
            out.append(f"# HELP {PREFIX + name} {help_}")
            out.append(f"# TYPE {PREFIX + name} histogram")
            out.extend(h.render(PREFIX + name, lb))
        return "\n".join(out) + "\n"
