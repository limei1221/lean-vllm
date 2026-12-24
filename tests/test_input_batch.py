"""Request state, step inputs, and the batches built from them. test_mtp.py runs them under a model."""

import random
from itertools import count

import numpy as np
import pytest
import torch
from conftest import FakeConfig, FakeEngine, FakeModelRunner, batch_of, batch_order

from lean_vllm.engine import input_batch
from lean_vllm.engine.buffers import HostTensor, StagedWriteTensor, upload
from lean_vllm.engine.input_batch import prepare_batch
from lean_vllm.engine.model_runner import ModelRunner
from lean_vllm.engine.request_state import RequestState
from lean_vllm.engine.scheduler import SchedulerOutput
from lean_vllm.engine.sequence import Sequence
from lean_vllm.engine.step_input import NewRequest, StepInput, StepInputBuilder
from lean_vllm.sampling_params import SamplingParams

CPU = torch.device("cpu")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
VOCAB = 5000


def make_state(num_rows=4, max_num_blocks=16, k=0, device=CPU) -> RequestState:
    return RequestState(num_rows, max_num_blocks, k, VOCAB, torch.device(device))


class TestBuffers:
    @pytest.mark.parametrize("device", DEVICES)
    def test_staged_writes_land_together_at_their_rows(self, device):
        tensor = StagedWriteTensor((4, 5), torch.int32, torch.device(device))
        tensor.stage(2, 3, [3, 1])
        tensor.stage(0, 1, [-1, -2, -5])
        assert not tensor.tensor.any()  # nothing is written before apply
        tensor.apply()
        want = [[0, -1, -2, -5, 0], [0] * 5, [0, 0, 0, 3, 1], [0] * 5]
        assert tensor.tensor.tolist() == want
        tensor.apply()  # nothing staged is left
        assert tensor.tensor.tolist() == want

    def test_a_write_past_its_row_is_refused(self):
        """It would land in the next request's row."""
        with pytest.raises(AssertionError, match="past its row"):
            StagedWriteTensor((4, 5), torch.int32, CPU).stage(1, 4, [1, 2])

    @pytest.mark.parametrize("device", DEVICES)
    def test_the_host_may_change_a_value_while_its_copy_is_queued(self, device):
        tensor = HostTensor(3, torch.float32, torch.device(device))
        tensor[1] = 0.5
        tensor.apply()
        tensor[1] = 0.25
        assert tensor.tensor.tolist() == [0, 0.5, 0]

    @pytest.mark.parametrize("device", DEVICES)
    def test_one_upload_holds_arrays_of_any_length_and_integer_type(self, device):
        arrays = dict(a=np.array([1, 2]), empty=np.array([], np.int64), mask=np.array([True, False, True]))
        assert {k: v.tolist() for k, v in upload(arrays, torch.device(device)).items()} == dict(
            a=[1, 2], empty=[], mask=[1, 0, 1]
        )


class TestRequestState:
    def test_a_request_keeps_its_row_and_a_released_row_is_reused(self):
        state = make_state(num_rows=2)
        state.update(StepInput(new=[NewRequest(7, [1], 0), NewRequest(8, [2], 0, temperature=0.5)]))
        row = state.rows[8]
        state.update(StepInput(released=[7], new=[NewRequest(9, [3], 16, top_k=3)]))
        assert state.rows[8] == row and state.num_rows == 2
        assert state.num_computed_tokens.tensor[state.rows[9]] == 16
        assert state.temperature.tensor[row] == 0.5 and state.top_k.tensor[state.rows[9]] == 3
        assert state.token_ids == {8: [2], 9: [3]}

    def test_it_grows_past_its_rows_and_keeps_what_they_hold(self):
        state = make_state(num_rows=1, k=2)
        state.update(StepInput(new=[NewRequest(0, [1], 5, temperature=0.5)], new_blocks=[(0, 0, [4, 6])]))
        state.last_token_ids[0], state.draft_token_ids[0] = 11, torch.tensor([12, 13])
        state.update(StepInput(new=[NewRequest(1, [1], 6), NewRequest(2, [1], 7)], new_blocks=[(2, 1, [9])]))
        rows = [state.rows[i] for i in range(3)]
        assert len(set(rows)) == 3 and state.num_rows == 4
        assert state.num_computed_tokens.tensor[rows].tolist() == [5, 6, 7]
        assert state.block_tables.tensor[rows, :2].tolist() == [[4, 6], [0, 0], [0, 9]]
        assert state.last_token_ids[0] == 11 and state.draft_token_ids[0].tolist() == [12, 13]
        assert state.temperature.tensor[rows].tolist() == [0.5, 0, 0]

    def test_a_top_k_past_the_vocab_is_no_top_k(self):
        """It filters nothing, and past int64 it would raise inside the step, which kills the engine core."""
        state = make_state()
        state.update(StepInput(new=[NewRequest(i, [1], 0, top_k=k) for i, k in enumerate((2**63, VOCAB, -1, 9))]))
        assert [state.top_k.tensor[state.rows[i]].item() for i in range(4)] == [0, 0, 0, 9]


class TestStepInputs:
    def scheduled(self, seq: Sequence, num_tokens: int, blocks: list[int]) -> Sequence:
        seq.num_scheduled_tokens = num_tokens
        seq.block_table = blocks
        return seq

    def test_a_request_is_sent_once_and_then_only_its_new_blocks(self):
        builder = StepInputBuilder(seed=0)
        seq = Sequence([1, 2, 3], SamplingParams(temperature=0.5))
        first = builder.build(SchedulerOutput([self.scheduled(seq, 3, [4])]))
        assert [r.token_ids for r in first.new] == [[1, 2, 3]] and first.new_blocks == [(seq.seq_id, 0, [4])]
        assert first.is_prefill == first.samples == [True]
        seq.num_cached_tokens, seq.is_prefill = 3, False
        seq.reserve_token()
        second = builder.build(SchedulerOutput([self.scheduled(seq, 1, [4, 9])]))
        assert second.new == [] and second.new_blocks == [(seq.seq_id, 1, [9])]
        third = builder.build(SchedulerOutput([self.scheduled(seq, 1, [4, 9])]))
        assert third.new == third.new_blocks == []

    def test_a_preempted_request_rejoins_in_full_with_the_same_seed(self):
        builder = StepInputBuilder(seed=0)
        seq = Sequence([1, 2, 3])
        (first,) = builder.build(SchedulerOutput([self.scheduled(seq, 3, [4])])).new
        seq.append_token(5)
        step = builder.build(SchedulerOutput([self.scheduled(seq, 4, [6])], released_seq_ids=[seq.seq_id]))
        assert step.released == [seq.seq_id] and step.new_blocks == [(seq.seq_id, 0, [6])]
        assert step.new[0].token_ids == [1, 2, 3, 5] and step.new[0].seed == first.seed

    def test_a_request_the_ranks_never_held_is_not_released(self):
        """One aborted while waiting finishes without ever running."""
        assert StepInputBuilder(seed=0).build(SchedulerOutput(released_seq_ids=[3])).released == []

    def test_a_release_waits_for_a_step_that_runs(self, make_engine):
        """The engine sends nothing for an empty step, so the scheduler must hold the id until the next one."""
        engine = make_engine()
        first = engine.add([1, 2, 3])
        engine.step()
        engine.abort_request(first.request_id)
        assert engine.scheduler.schedule().released_seq_ids == []
        engine.add([4, 5])
        assert engine.scheduler.schedule().released_seq_ids == [first.seq_id]
        assert engine.scheduler.schedule().released_seq_ids == []

    def test_seeds_depend_on_the_order_of_requests_alone(self):
        def seeds(seed):
            builder = StepInputBuilder(seed)
            return [builder._new_request(Sequence([1])).seed for _ in range(3)]

        assert seeds(0) == seeds(0) and len({*seeds(0), *seeds(1)}) == 6


def reference_batch(seqs: list[Sequence], last_tokens: dict[int, int], block_size: int) -> dict:
    """prepare_batch without drafts, one token at a time. last_tokens has each decoding sequence's by seq_id."""
    want = dict(input_ids=[], positions=[], slot_mapping=[], cu_seqlens_q=[0], cu_seqlens_k=[0], context_lens=[])
    last_index = {}
    for seq in batch_order(seqs):
        start, end = seq.num_cached_tokens, seq.num_cached_tokens + seq.num_scheduled_tokens
        want["input_ids"] += seq[start:end] if seq.is_prefill else [last_tokens[seq.seq_id]]
        want["positions"] += range(start, end)
        want["slot_mapping"] += [
            seq.block_table[p // block_size] * block_size + p % block_size for p in range(start, end)
        ]
        want["cu_seqlens_q"].append(want["cu_seqlens_q"][-1] + seq.num_scheduled_tokens)
        want["cu_seqlens_k"].append(want["cu_seqlens_k"][-1] + end)
        want["context_lens"].append(end)
        if end == seq.num_planned_tokens:
            last_index[seq.seq_id] = want["cu_seqlens_q"][-1] - 1
    want["logits_indices"] = [last_index[seq.seq_id] for seq in seqs if seq.seq_id in last_index]
    return want


class CheckingRunner(FakeModelRunner):
    """Build each step's batch on one long-lived state, and check it against the reference."""

    def __init__(self, device: str):
        super().__init__()
        self.runner = ModelRunner.__new__(ModelRunner)
        self.runner.block_size = 8
        self.runner.state = make_state(num_rows=2, max_num_blocks=64, device=device)  # few rows, so that it grows
        self.builder = StepInputBuilder(seed=0)
        self.last_tokens: dict[int, int] = {}
        self.num_mixed = 0

    def build(self, output: SchedulerOutput):
        """What LLMEngine calls in place of StepInputBuilder.build."""
        return output.scheduled, self.builder.build(output)

    def run(self, scheduled_and_step):
        seqs, step = scheduled_and_step
        batch = self.runner._prepare(step)
        context, want = batch.context, reference_batch(seqs, self.last_tokens, 8)
        assert batch.input_ids.tolist() == want["input_ids"]
        assert batch.positions.tolist() == want["positions"]
        for key in ("slot_mapping", "cu_seqlens_q", "cu_seqlens_k", "context_lens"):
            assert context[key].tolist() == want[key] and context[key].dtype == torch.int32, key
        assert context["cu_seqlens_q_host"] == want["cu_seqlens_q"]
        assert context["cu_seqlens_k_host"] == want["cu_seqlens_k"]
        assert context["max_seqlen_q"] == max(seq.num_scheduled_tokens for seq in seqs)
        assert context["max_seqlen_k"] == max(want["context_lens"])
        assert context["is_prefill"] == any(seq.is_prefill for seq in seqs)
        if context["is_prefill"]:
            assert context["logits_indices"].tolist() == want["logits_indices"]
        else:
            assert context["logits_indices"] is None and want["logits_indices"] == list(range(len(seqs)))
        for seq, table in zip(batch_order(seqs), context["block_tables"].tolist()):
            used = (seq.num_cached_tokens + seq.num_scheduled_tokens + 7) // 8
            assert table[:used] == seq.block_table[:used]  # a column past them is never read
        sampling = [seq for seq in seqs if self._samples(seq)]
        temperatures = self.runner.state.temperature.tensor[batch.sampling_state_rows]
        assert temperatures.tolist() == pytest.approx([seq.temperature for seq in sampling])
        self.num_mixed += len({seq.is_prefill for seq in seqs}) == 2
        pending = super().run(seqs)
        self.last_tokens.update((seq.seq_id, token) for seq, token in zip(sampling, pending.tolist()))
        self.runner._advance(batch, torch.tensor(pending.tolist(), dtype=torch.int64, device=batch.rows.device))
        return pending


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("seed", range(3))
def test_batches_match_the_per_token_loops(device, async_scheduling, seed):
    """Chunked prompts, prefix hits, aborts, and a cache small enough to preempt."""
    rng = random.Random(seed)
    Sequence.counter, Sequence.block_size = count(), 8
    runner = CheckingRunner(device)
    config = FakeConfig(num_kvcache_blocks=24, max_num_batched_tokens=40, async_scheduling=async_scheduling)
    engine = FakeEngine(config, runner)
    engine.step_inputs = runner
    shared = [rng.randrange(1000) for _ in range(24)]
    added = []
    for _ in range(150):
        if len(added) < 40 and rng.random() < 0.5:
            prompt = shared[: rng.choice([0, 8, 24])] + [rng.randrange(1000) for _ in range(rng.randint(1, 50))]
            params = SamplingParams(temperature=rng.choice([0, 0.7]), max_tokens=rng.randint(1, 30))
            added.append(engine.add(prompt, params))
        if added and rng.random() < 0.05:
            engine.abort_request(rng.choice(added).request_id)
        engine.step()
    engine.run_to_completion()

    assert sum(seq.num_preemptions for seq in added) and runner.num_mixed
    state = runner.runner.state
    assert len(state.rows) == len(runner.builder.num_sent_blocks) <= 2 * config.max_num_seqs
    assert len(state.rows) + len(state.free_rows) == state.num_rows


@pytest.mark.parametrize("decodes_latents", [True, False], ids=["latents", "expanded"])
def test_rows_verifying_as_many_drafts_decode_whole_when_latents_are_attended(decodes_latents):
    """MLA decodes them in one call, every token samples, and a full graph can hold them.
    A backend that expands latents prefills them, and rows of other lengths split."""
    rows = []
    for i in range(2):
        seq = Sequence([10 + i, 20 + i])
        seq.append_token(30 + i)
        seq.num_cached_tokens, seq.num_scheduled_tokens, seq.is_prefill = 2, 3, False
        seq.spec_token_ids = [40 + i, 50 + i]
        seq.block_table = [i]
        rows.append(seq)

    context = batch_of(rows, 8, num_speculative_tokens=2, decodes_latents=decodes_latents).context
    assert context["is_prefill"] is not decodes_latents
    assert (context["logits_indices"] is None) is decodes_latents

    rows[1].spec_token_ids, rows[1].num_scheduled_tokens = [41], 2
    context = batch_of(rows, 8, num_speculative_tokens=2, decodes_latents=decodes_latents).context
    assert context["is_prefill"]


def test_the_device_moves_a_row_back_by_its_rejected_drafts():
    """The host schedules as if every draft were kept; only the device knows better until the tokens arrive."""
    state = make_state(k=2)
    state.update(StepInput(new=[NewRequest(0, [1] * 7, 0)], new_blocks=[(0, 0, [5, 3, 8])]))
    row = state.rows[0]
    state.num_computed_tokens.tensor[row] = 7  # the host's count is 9: both drafts of the step before were rejected
    state.last_token_ids[row], state.draft_token_ids[row] = 40, torch.tensor([41, 42])
    step = StepInput(seq_ids=[0], num_computed_tokens=[9], num_scheduled_tokens=[3], is_prefill=[False], samples=[True])

    batch = prepare_batch(step, state, 8, decodes_latents=True)

    assert batch.input_ids.tolist() == [40, 41, 42]
    assert batch.positions.tolist() == [7, 8, 9]
    assert batch.context["slot_mapping"].tolist() == [5 * 8 + 7, 3 * 8, 3 * 8 + 1]
    assert batch.context["context_lens"].tolist() == [10] and batch.context["cu_seqlens_k"].tolist() == [0, 10]
    assert batch.context["cu_seqlens_k_host"] == [0, 12]  # an upper bound
    # A backend that expands latents plans on the host, so it reads the exact count back.
    batch = prepare_batch(step, state, 8, decodes_latents=False)
    assert batch.context["is_prefill"] and batch.context["cu_seqlens_k_host"] == [0, 10]


def test_a_dummy_step_leaves_no_state_behind():
    runner = ModelRunner.__new__(ModelRunner)
    runner.device, runner.block_size, runner.state = CPU, 8, make_state()
    context = runner._dummy_context(5)
    assert context["block_tables"] is None and context["cu_seqlens_q_host"] == [0, 5]
    runner.run_model = lambda ids, positions, is_prefill: torch.zeros(2, VOCAB)
    assert runner.run(StepInput.dummy(2, 6)).tolist() == [0, 0]
    assert not runner.state.rows and len(runner.state.free_rows) == runner.state.num_rows


@pytest.mark.skipif(not torch.cuda.is_available() or input_batch._IMPORT_ERROR is not None, reason="needs Triton")
@pytest.mark.parametrize("k", [0, 3])
@pytest.mark.parametrize("has_blocks", [False, True])
def test_the_input_kernel_matches_the_torch_path(k, has_blocks):
    generator = torch.Generator("cuda").manual_seed(0)
    state = make_state(num_rows=32, max_num_blocks=64, k=k, device="cuda")
    for tensor in (state.block_tables.tensor, state.last_token_ids, state.draft_token_ids):
        tensor.random_(0, 1000, generator=generator)
    state.num_computed_tokens.tensor.random_(0, 400, generator=generator)
    is_decode = np.arange(20) % 3 == 0
    lens = np.where(is_decode, 1 + np.arange(20) % (k + 1), 1 + 31 * np.arange(20))  # up to 590, over two blocks
    cu_q = np.concatenate([[0], np.cumsum(lens)])
    arrays = dict(rows=np.random.permutation(32)[:20], cu_q=cu_q, lens=lens, is_decode=is_decode)
    arrays["input_ids"] = np.where(np.repeat(is_decode, lens), 0, np.arange(cu_q[-1]))
    want, got = upload(arrays, state.device), upload(arrays, state.device)
    want_rest = input_batch._fill_inputs_torch(want, state, 8, has_blocks)
    got_rest = input_batch._fill_inputs_triton(got, state, 8, has_blocks)
    for a, b in zip((got["input_ids"], *got_rest), (want["input_ids"], *want_rest)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
