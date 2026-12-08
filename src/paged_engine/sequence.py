"""Request / sequence bookkeeping."""

from __future__ import annotations

import enum
import itertools
import time
from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 16
    temperature: float = 0.0  # 0 => greedy
    n: int = 1  # parallel samples sharing the prompt's KV blocks
    seed: int | None = None
    ignore_eos: bool = False
    eos_token_id: int = 50256  # GPT-2 <|endoftext|>


class SeqStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


_seq_counter = itertools.count()


class Sequence:
    """One generation stream. A request with n > 1 owns n sequences."""

    def __init__(
        self,
        request: Request,
        token_ids: list[int],
        prompt_len: int,
        generator: torch.Generator | None,
    ) -> None:
        self.seq_id = next(_seq_counter)
        self.request = request
        self.token_ids = token_ids
        self.prompt_len = prompt_len
        self.num_computed = 0  # tokens whose K/V currently sit in the cache
        self.status = SeqStatus.WAITING
        self.generator = generator
        self.num_preemptions = 0
        self.last_token_time: float | None = None

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len :]

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def arrival_time(self) -> float:
        return self.request.arrival_time

    def __repr__(self) -> str:
        return (
            f"Sequence(id={self.seq_id}, req={self.request.request_id}, "
            f"len={self.num_tokens}, computed={self.num_computed}, {self.status.value})"
        )


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    params: SamplingParams
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None
    finish_time: float | None = None
    seqs: list[Sequence] = field(default_factory=list)
    pending_forks: int = 0

    @property
    def finished(self) -> bool:
        return bool(self.seqs) and all(s.status is SeqStatus.FINISHED for s in self.seqs)

    def make_generator(self, index: int) -> torch.Generator | None:
        if self.params.temperature == 0:
            return None
        g = torch.Generator()
        if self.params.seed is not None:
            g.manual_seed(self.params.seed + index)
        else:
            g.seed()
        return g
