"""The real engine loop with a fake runner: no model loading or GPU needed."""

import asyncio
from dataclasses import dataclass
from functools import wraps
from itertools import count

import numpy as np
import pytest
import torch

from lean_vllm.engine.input_batch import InputBatch, decode_query_len, prepare_batch
from lean_vllm.engine.llm_engine import LLMEngine
from lean_vllm.engine.metrics import Metrics
from lean_vllm.engine.output import RequestOutput
from lean_vllm.engine.request_state import RequestState
from lean_vllm.engine.scheduler import Scheduler, SchedulerOutput
from lean_vllm.engine.sequence import Sequence
from lean_vllm.engine.step_input import NewRequest, StepInput
from lean_vllm.kv_transfer import KVConnectorOutput
from lean_vllm.sampling_params import SamplingParams

EOS = 7


@dataclass
class FakeConfig:
    """The fields Scheduler reads. Config itself needs a model directory on disk."""

    num_kvcache_blocks: int = 64
    kvcache_block_size: int = 8
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 1024
    max_model_len: int = 4096
    eos_token_ids: frozenset[int] = frozenset({EOS})
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    prefix_caching_hash_algo: str = "sha256"
    scheduling_policy: str = "fcfs"
    long_prefill_token_threshold: int = 0
    async_scheduling: bool = False  # off, unlike Config: most tests count steps in sync order
    tensor_parallel_size: int = 1
    kv_transfer: object = None  # a KVTransferConfig turns the connector on
    speculative: object = None  # a SpeculativeConfig turns drafting on


class FakeSampledTokens:
    """What ModelRunner.run returns, without torch."""

    def __init__(self, token_ids: list[int]):
        self._token_ids = token_ids

    def tolist(self) -> list[int]:
        return self._token_ids


class FakeModelRunner:
    """Stands in for ModelRunner: same call() surface, deterministic tokens, every batch recorded.

    Its run() takes the scheduled sequences themselves; FakeLLMEngine builds no StepInput."""

    step_kind = "enforced"

    def __init__(self, eos_after: dict[str, int] | None = None):
        self.eos_after = eos_after or {}
        self.batches: list[tuple[bool, list[tuple[str, int]]]] = []
        self.kv_metadata: list = []  # what each kv_connector_step was handed
        self.kv_outputs: list = []  # what the next ones report, oldest first

    def kv_connector_step(self, metadata):
        self.kv_metadata.append(metadata)
        return self.kv_outputs.pop(0) if self.kv_outputs else KVConnectorOutput()

    def call(self, method_name, *args):
        return getattr(self, method_name)(*args)

    def run(self, seqs: list[Sequence]) -> "FakeSampledTokens":
        is_prefill = any(seq.is_prefill for seq in seqs)
        self.batches.append((is_prefill, [(seq.request_id, seq.num_scheduled_tokens) for seq in seqs]))
        return FakeSampledTokens([self._token(seq) for seq in seqs if self._samples(seq)])

    @staticmethod
    def _samples(seq: Sequence) -> bool:
        return seq.num_cached_tokens + seq.num_scheduled_tokens >= seq.num_planned_tokens

    @staticmethod
    def _completion_index(seq: Sequence) -> int:
        """Which completion token this row is about to produce, read off the batch so a recomputed suffix repeats."""
        return seq.num_cached_tokens + seq.num_scheduled_tokens - seq.num_prompt_tokens

    def _token(self, seq: Sequence) -> int:
        limit = self.eos_after.get(seq.request_id)
        index = self._completion_index(seq)
        if limit is not None and index >= limit:
            return EOS
        return 1000 + seq.seq_id * 100 + index

    def exit(self):
        pass


class ScheduledSequences:
    """Stands in for StepInputBuilder."""

    def build(self, output: SchedulerOutput) -> list[Sequence]:
        return output.scheduled


class FakeLLMEngine(LLMEngine):
    """The production step loop with a fake runner and direct scheduler admission."""

    tokenizer = None

    def __init__(self, config: FakeConfig, runner: FakeModelRunner):
        self.config = config
        self.scheduler = Scheduler(config)
        self.model_runner = runner
        self.step_inputs = ScheduledSequences()
        self.metrics = Metrics()
        self.last_output = None
        self.in_flight = None
        self.profiler = None
        self.output_processor = None
        self.ps = []

    def add(
        self, prompt: list[int], sampling_params: SamplingParams | None = None, request_id: str | None = None
    ) -> Sequence:
        seq = Sequence(prompt, sampling_params or SamplingParams(), request_id)
        self.scheduler.add(seq)
        self.metrics.record_received()
        return seq

    def add_request(self, prompt: list[int], sampling_params=None, request_id: str | None = None) -> str:
        return self.add(prompt, sampling_params, request_id).request_id

    def _launch(self):
        self.last_output = super()._launch()
        return self.last_output


class FakeEngine(FakeLLMEngine):
    """Scheduler tests consume only outputs; core-client tests use FakeLLMEngine's full step result."""

    def step(self) -> list[RequestOutput]:
        outputs, _, _ = super().step()
        return outputs

    def run_to_completion(self, max_steps: int = 500) -> dict[str, list[int]]:
        """Completion token ids per request, as generate() would accumulate them."""
        outputs: dict[str, list[int]] = {}
        for _ in range(max_steps):
            if self.is_finished():
                return outputs
            for output in self.step():
                outputs.setdefault(output.request_id, []).extend(output.token_ids)
        raise AssertionError("engine did not finish; a sequence is stuck")


def batch_of(
    seqs: list[Sequence], block_size: int, num_speculative_tokens: int = 0, decodes_latents: bool = True
) -> InputBatch:
    """The batch of these scheduled sequences, on a device that holds what their earlier steps would have left."""
    has_blocks = any(seq.block_table for seq in seqs)
    ids = [seq.seq_id for seq in seqs]
    state = RequestState(len(seqs), 64, num_speculative_tokens, vocab_size=1000, device=torch.device("cpu"))
    step = StepInput(
        new=[NewRequest(seq.seq_id, seq.token_ids, seq.num_cached_tokens) for seq in seqs],
        new_blocks=[(seq.seq_id, 0, seq.block_table) for seq in seqs],
        seq_ids=ids,
        num_computed_tokens=[seq.num_cached_tokens for seq in seqs],
        num_scheduled_tokens=[seq.num_scheduled_tokens for seq in seqs],
        is_prefill=[seq.is_prefill for seq in seqs],
        samples=[seq.num_cached_tokens + seq.num_scheduled_tokens >= seq.num_planned_tokens for seq in seqs],
        is_dummy=not has_blocks,
    )
    state.update(step)
    for seq in seqs:
        row = state.rows[seq.seq_id]
        state.last_token_ids[row] = seq.token_ids[-1]
        state.draft_token_ids[row, : len(seq.spec_token_ids)] = torch.tensor(seq.spec_token_ids, dtype=torch.int64)
    return prepare_batch(step, state, block_size, decodes_latents)


def batch_order(seqs: list[Sequence], num_speculative_tokens: int = 0) -> list[Sequence]:
    """prepare_batch's row order: rows of decode_query_len first, scheduler order kept within each group."""
    query_len = decode_query_len(np.array([seq.num_scheduled_tokens for seq in seqs]), num_speculative_tokens)
    return sorted(seqs, key=lambda seq: seq.num_scheduled_tokens != query_len)


def by_label(metric) -> dict:
    """A counter's or gauge's value per label value; None keys the one value of an unlabelled metric."""
    (family,) = metric.collect()
    names = (family.name, family.name + "_total")
    return {next(iter(s.labels.values()), None): s.value for s in family.samples if s.name in names}


def total(metric) -> float:
    """A counter's total over its labels, or a gauge's value."""
    return sum(by_label(metric).values())


def observed(histogram, suffix: str = "_count") -> float:
    """A histogram's observation count, or with suffix "_sum" their sum."""
    (family,) = histogram.collect()
    return next(s.value for s in family.samples if s.name == family.name + suffix)


def asyncio_test(test):
    """No async plugin in the dev group, so each test drives its own loop."""

    @wraps(test)
    def wrapper(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return wrapper


@pytest.fixture(autouse=True)
def _reset_sequence_globals():
    """What Sequence takes from Config, plus the id counter, is class state."""
    saved = (Sequence.block_size, Sequence.enable_prefix_caching, Sequence.hash_algo, Sequence.counter)
    Sequence.counter = count()  # so seq ids are deterministic per test
    yield
    (Sequence.block_size, Sequence.enable_prefix_caching, Sequence.hash_algo, Sequence.counter) = saved


@pytest.fixture
def make_engine():
    def _make(eos_after: dict[int, int] | None = None, **overrides) -> FakeEngine:
        config = FakeConfig(**overrides)
        Sequence.counter = count()  # each engine gets its own seq ids, so two engines compare like-for-like
        Sequence.block_size = config.kvcache_block_size
        Sequence.enable_prefix_caching = config.enable_prefix_caching
        Sequence.hash_algo = config.prefix_caching_hash_algo
        return FakeEngine(config, FakeModelRunner(eos_after))

    return _make
