"""ModelRunner without a model: capture sizes, graph choice, warmup and cache allocation, and recomputed batches."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from conftest import batch_of
from torch import nn

from lean_vllm.attention import TorchAttention
from lean_vllm.config import _free_port
from lean_vllm.engine import model_runner as model_runner_module
from lean_vllm.engine.model_runner import ModelRunner, cudagraph_capture_sizes
from lean_vllm.engine.request_state import RequestState
from lean_vllm.engine.step_input import NewRequest, StepInput
from lean_vllm.layers.attention import Attention, MLAAttention
from lean_vllm.sampling_params import SamplingParams
from lean_vllm.utils.context import Context, get_context


@pytest.fixture
def runner():
    # Skip model loading and process-group startup.
    runner = ModelRunner.__new__(ModelRunner)
    runner.rank = 0
    runner.device = torch.device("cpu")
    runner.block_size = 8
    runner.state = RequestState(8, 16, 0, vocab_size=100, device=runner.device)
    return runner


def test_sampling_takes_the_cheapest_path_the_batch_allows(runner, monkeypatch):
    """All greedy needs no temperatures, and without top-k or top-p no sort. Requests outside the batch don't count."""
    calls = []
    monkeypatch.setattr(
        model_runner_module, "sample", lambda logits, rows, positions, *params: calls.append(params) or rows
    )
    params = [dict(temperature=0.0), dict(temperature=0.5), dict(temperature=0.5, top_p=0.9)]
    for i, kwargs in enumerate(params):
        step = StepInput.dummy(1, 3)
        step.new[0] = NewRequest(step.seq_ids[0], [10, 11, 12], 0, **kwargs)
        runner._sample(torch.zeros(1, 100), runner._prepare(step))
        temperatures, _, top_k, top_p = calls[-1]
        assert (temperatures is None) == (i == 0)
        assert (top_k is None) == (top_p is None) == (i < 2)
        runner.state.rows[i] = runner.state.rows.pop(-1)  # it stays, under another id
        runner.state.token_ids[i] = runner.state.token_ids.pop(-1)


def test_a_failed_step_leaves_no_context_behind(runner):
    """The next step, or a graph capture, must not read this one's layout."""

    def explode(input_ids, positions, is_prefill):
        assert get_context().is_prefill
        raise RuntimeError("boom")

    runner.run_model = explode
    with pytest.raises(RuntimeError, match="boom"):
        runner.run(StepInput.dummy(1, 3))
    assert get_context() == Context()


class TestCaptureSizes:
    """vLLM 0.26's defaults, so a step pads to the same size on both engines."""

    def test_the_benchmark_config_captures_what_vllm_does(self):
        """256 sequences and an 8192-token budget: 51 piecewise sizes from 1 to 512, 35 full ones to 256."""
        sizes = cudagraph_capture_sizes(256, 8192)
        assert sizes == [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, 513, 16))
        assert len(sizes) == 51
        assert len([size for size in sizes if size <= 256]) == 35

    def test_the_sizes_stop_at_512(self):
        assert cudagraph_capture_sizes(1024, 8192)[-1] == 512

    def test_a_budget_under_the_top_is_captured_itself(self):
        assert cudagraph_capture_sizes(256, 300)[-4:] == [256, 272, 288, 300]

    def test_few_sequences_capture_up_to_twice_their_count(self):
        assert cudagraph_capture_sizes(4, 8192) == [1, 2, 4, 8]
        assert cudagraph_capture_sizes(1, 8192) == [1, 2]

    @pytest.mark.parametrize("max_num_seqs, budget", [(1, 1), (3, 4096), (100, 8192), (256, 200), (2048, 16384)])
    def test_sizes_are_sorted_unique_and_within_both_limits(self, max_num_seqs, budget):
        sizes = cudagraph_capture_sizes(max_num_seqs, budget)
        assert sizes == sorted(set(sizes)) and sizes[0] == 1
        assert sizes[-1] <= min(2 * max_num_seqs, 512, budget)


class TestStepKind:
    """Which capture, if any, a step is eligible for. Pure: shape and config."""

    @pytest.fixture
    def runner(self, runner):
        runner.cudagraph_mode = "full_and_piecewise"
        runner.graph_bs = [1, 2, 4, 8, 16]
        runner.piecewise_bs = [256, 512, 1024]
        return runner

    def test_a_small_decode_batch_replays_a_full_graph(self, runner):
        assert runner._step_kind(is_prefill=False, num_tokens=8) == "graph"

    def test_a_verify_step_replays_the_graph_of_its_rows(self, runner):
        """With 2 drafts a graph's rows hold 3 queries each, so the graph of 16 rows holds 48 tokens."""
        runner.graph_query_len = 3
        assert runner._step_kind(is_prefill=False, num_tokens=48, query_len=3) == "graph"
        assert runner._step_kind(is_prefill=False, num_tokens=51, query_len=3) == "decode"

    def test_one_query_rows_skip_graphs_of_verifying_rows(self, runner):
        """The full graphs hold the uniform 1 + drafts decode alone."""
        runner.graph_query_len = 3
        assert runner._step_kind(is_prefill=False, num_tokens=8) == "decode"

    def test_a_decode_batch_past_the_buckets_runs_eager(self, runner):
        assert runner._step_kind(is_prefill=False, num_tokens=17) == "decode"

    def test_a_prefill_step_goes_piecewise(self, runner):
        assert runner._step_kind(is_prefill=True, num_tokens=512) == "piecewise"

    def test_a_prefill_step_past_the_buckets_stays_eager(self, runner):
        assert runner._step_kind(is_prefill=True, num_tokens=2048) == "prefill"

    def test_a_prefill_step_under_the_smallest_bucket_stays_eager(self, runner):
        """No smaller bucket was captured, so there is nothing to pad into."""
        assert runner._step_kind(is_prefill=True, num_tokens=8) == "prefill"

    def test_a_mode_without_piecewise_leaves_prefill_eager(self, runner):
        runner.cudagraph_mode = "full"
        assert runner._step_kind(is_prefill=True, num_tokens=512) == "prefill"

    def test_a_mode_without_full_sends_decode_piecewise(self, runner):
        runner.cudagraph_mode = "piecewise"
        assert runner._step_kind(is_prefill=False, num_tokens=512) == "piecewise"

    def test_a_small_decode_under_piecewise_alone_runs_eager_as_decode(self, runner):
        """Not oversized: it is under the smallest piecewise bucket, and no full graph exists."""
        runner.cudagraph_mode = "piecewise"
        assert runner._step_kind(is_prefill=False, num_tokens=8) == "decode"

    def test_none_is_enforced_eager(self, runner):
        runner.cudagraph_mode = "none"
        assert runner._step_kind(is_prefill=False, num_tokens=8) == "enforced"

    def test_a_mode_naming_a_capture_that_never_happened_falls_back(self, runner):
        """The mode is what was asked for; the bucket lists are what exists."""
        runner.piecewise_bs = []
        assert runner._step_kind(is_prefill=True, num_tokens=512) == "prefill"
        runner.graph_bs = []
        assert runner._step_kind(is_prefill=False, num_tokens=8) == "decode"


class TestCudagraphMode:
    """What the layers' backends leave capturable. Pure: config and layers."""

    def mode(self, mode, *full_safe):
        layers = [
            type("FakeLayer", (), {"supports_full_cudagraph": lambda self, safe=safe: safe})() for safe in full_safe
        ]
        return ModelRunner._cudagraph_mode(mode, layers)

    def test_one_layer_that_cannot_be_captured_costs_the_full_graphs(self):
        """A full graph holds every layer's attention, so one host-planned decode rules it out."""
        assert self.mode("full_and_piecewise", True, False) == "piecewise"
        assert self.mode("full", True, False) == "none"

    def test_capturable_layers_keep_the_mode(self):
        assert self.mode("full_and_piecewise", True, True) == "full_and_piecewise"
        assert self.mode("piecewise", False) == "piecewise"


class TestFullCudagraphSupport:
    """Which layers a full graph may hold, by kind and backend."""

    @staticmethod
    def backend(decodes_latents=True, full_safe=True, full=True):
        return type(
            "FakeBackend",
            (),
            {
                "supports_mla_decode": staticmethod(lambda: decodes_latents),
                "supports_full_cudagraph_mla_decode": staticmethod(lambda: full_safe),
                "supports_full_cudagraph": staticmethod(lambda: full),
            },
        )

    @staticmethod
    def mla_layer(backend):
        layer = MLAAttention.__new__(MLAAttention)
        torch.nn.Module.__init__(layer)
        layer.backend = backend
        return layer

    def test_an_mla_layer_without_latent_decode_cannot_be_captured(self):
        """It would capture attention expanding latents, which needs the step's host plan."""
        assert not self.mla_layer(self.backend(decodes_latents=False)).supports_full_cudagraph()

    def test_an_mla_decode_that_bakes_a_schedule_cannot_be_captured(self):
        assert not self.mla_layer(self.backend(full_safe=False)).supports_full_cudagraph()

    def test_a_replay_safe_mla_decode_can_be_captured(self):
        assert self.mla_layer(self.backend()).supports_full_cudagraph()

    def test_a_plain_layer_asks_its_backend(self):
        for full in (True, False):
            layer = Attention(2, 8, 0.5, 1, backend=TorchAttention)
            layer.backend = self.backend(full=full)
            assert layer.supports_full_cudagraph() is full


@pytest.mark.parametrize("chunked", [False, True])
def test_preemption_recomputes_the_generated_suffix(make_engine, chunked):
    engine = make_engine(num_kvcache_blocks=6, enable_chunked_prefill=chunked)
    first = engine.add(list(range(13)), SamplingParams(max_tokens=16, ignore_eos=True))
    second = engine.add(list(range(100, 108)), SamplingParams(max_tokens=16, ignore_eos=True))
    # The first request needs another block while the second is mid-block.
    for _ in range(16):
        engine.step()
    # Drain the in-flight step without launching another, so schedule() below sees fresh state.
    pending = engine.in_flight
    engine.scheduler.reconcile(pending.rows, pending.pending.tolist())
    engine.in_flight = None
    assert first.is_finished
    assert second.num_preemptions == 1
    assert second.num_tokens == 20

    scheduled = engine.scheduler.schedule().scheduled
    batch = batch_of(scheduled, block_size=8)

    assert batch.context["is_prefill"]
    assert batch.input_ids.tolist() == [1108, 1109, 1110, 1111]
    assert batch.positions.tolist() == [16, 17, 18, 19]
    assert batch.context["logits_indices"].tolist() == [3]
    rows = engine.scheduler.advance(scheduled)
    stepped = engine.scheduler.reconcile(rows, [1112])
    assert stepped == [second]
    assert second.num_completion_tokens == 13
    assert second.num_cached_tokens == 20
    engine.run_to_completion()
    assert second.finish_reason == "length"
    assert not engine.scheduler.block_manager.used_block_ids


def test_recomputed_suffix_stays_prefill_across_chunks(make_engine):
    engine = make_engine(num_kvcache_blocks=2, max_num_batched_tokens=2)
    seq = engine.add([10, 11], SamplingParams(max_tokens=8, ignore_eos=True))
    # A requeued sequence retains generated tokens, but may have no cached prefix.
    for token in [20, 21, 22, 23, 24, 25, 26]:
        seq.append_token(token)
    seq.num_preemptions = 1

    for expected_ids, expected_positions in [
        ([10, 11], [0, 1]),
        ([20, 21], [2, 3]),
        ([22, 23], [4, 5]),
        ([24, 25], [6, 7]),
        ([26], [8]),
    ]:
        scheduled = engine.scheduler.schedule().scheduled
        assert scheduled == [seq]
        batch = batch_of(scheduled, block_size=8)
        assert batch.context["is_prefill"]
        assert batch.input_ids.tolist() == expected_ids
        assert batch.positions.tolist() == expected_positions
        assert len(seq.block_table) == 2  # replay uses the blocks reserved at admission
        last = expected_positions == [8]
        assert batch.context["logits_indices"].tolist() == ([0] if last else [])
        rows = engine.scheduler.advance(scheduled)
        stepped = engine.scheduler.reconcile(rows, [27] if last else [])
        assert stepped == ([seq] if last else [])

    assert seq.completion_token_ids == [20, 21, 22, 23, 24, 25, 26, 27]
    assert seq.finish_reason == "length"
    assert engine.is_finished()
    assert not engine.scheduler.block_manager.used_block_ids


class StubAttention(Attention):
    def __init__(self):
        nn.Module.__init__(self)

    def kv_cache_shape(self, num_blocks, block_size, layout="NHD"):
        return (num_blocks, block_size)

    def bind_kv_cache(self, cache, layout):
        self.cache = cache


def allocate_on_rank(rank: int, port: int, out: str):
    """Give each rank a different amount of free memory; rank 1 has the least."""
    dist.init_process_group("gloo", init_method=f"tcp://localhost:{port}", rank=rank, world_size=2)
    try:
        model_runner_module.dev.kvcache_bytes = lambda device, config: [1024, 512][rank]
        runner = ModelRunner.__new__(ModelRunner)
        runner.rank, runner.world_size, runner.block_size = rank, 2, 8
        runner.device, runner.model = torch.device("cpu"), StubAttention()
        hf_config = SimpleNamespace(dtype=torch.float32)
        runner.config = SimpleNamespace(num_kvcache_blocks=-1, kv_cache_layout="NHD", hf_config=hf_config)
        runner.allocate_kv_cache()
        torch.save((runner.config.num_kvcache_blocks, runner.model.cache.size(0)), f"{out}/{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_every_rank_allocates_the_smallest_ranks_block_count(tmp_path):
    """The scheduler hands out rank 0's block ids, so they must exist on every rank."""
    mp.spawn(allocate_on_rank, args=(_free_port(), str(tmp_path)), nprocs=2)
    assert [torch.load(tmp_path / f"{rank}.pt") for rank in range(2)] == [(16, 16), (16, 16)]


class TestDummySamplerRun:
    """Warmup must reach the peak of sampling one row per sequence."""

    @pytest.fixture
    def sampled(self, runner, monkeypatch):
        """What sample() is called with: the logits' shape, then its other arguments."""
        runner.config = SimpleNamespace(
            max_num_seqs=6, max_num_batched_tokens=1024, hf_config=SimpleNamespace(hidden_size=8)
        )
        runner.model = SimpleNamespace(compute_logits=lambda hidden: torch.zeros(hidden.size(0), 32))
        calls = []
        monkeypatch.setattr(model_runner_module, "sample", lambda logits, *args: calls.append((logits.shape, *args)))
        return calls

    def test_it_samples_off_the_greedy_path_with_and_without_top_k_and_top_p(self, runner, sampled):
        """Each compiles its own kernel, and the truncated one also holds the sort's memory."""
        runner._dummy_sampler_run()
        (shape, _, _, temperatures, _), (_, _, _, _, _, top_k, top_p) = sampled
        assert shape == (6, 32) and (temperatures > 0).all()
        assert (top_k == 31).all() and (top_p < 1).all()

    def test_drafts_add_rows_up_to_the_token_budget(self, runner, sampled):
        runner.num_speculative_tokens = 2
        runner._dummy_sampler_run()
        runner.config.max_num_batched_tokens = 4
        runner._dummy_sampler_run()
        assert [shape for shape, *_ in sampled[::2]] == [(18, 32), (4, 32)]

    def test_running_out_of_memory_names_the_knobs(self, runner, sampled, monkeypatch):
        def oom(*args):
            raise torch.OutOfMemoryError("CUDA out of memory")

        monkeypatch.setattr(model_runner_module, "sample", oom)
        with pytest.raises(RuntimeError, match="lower max_num_seqs or gpu_memory_utilization"):
            runner._dummy_sampler_run()
