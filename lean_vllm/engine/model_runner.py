import logging
import math
from collections import Counter
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
from torch.profiler import record_function

from lean_vllm.config import FULL_MODES, PIECEWISE_MODES, Config
from lean_vllm.engine.compilation import PiecewiseBackend, compile_piecewise, mark_dynamic_tokens
from lean_vllm.engine.cuda_graphs import (
    capture_graph,
    full_graph_buffers,
    pad_to_bucket,
    replay_full_graph,
    smallest_fitting,
)
from lean_vllm.engine.input_batch import InputBatch, prepare_batch
from lean_vllm.engine.request_state import RequestState
from lean_vllm.engine.sampled_tokens import SampledTokens
from lean_vllm.engine.step_input import StepInput
from lean_vllm.kv_transfer import KVConnectorMetadata, KVConnectorOutput, KVOutputAggregator, create_worker_connector
from lean_vllm.layers.attention import Attention, MLAAttention, register_layers
from lean_vllm.layers.fp8 import Fp8Config, check_device, set_fp8_config
from lean_vllm.layers.sampler import sample
from lean_vllm.models import get_drafter_class, get_model_class
from lean_vllm.spec_decode import verify_drafts
from lean_vllm.spec_decode.mtp_proposer import MTPProposer
from lean_vllm.utils import device as dev
from lean_vllm.utils.context import Context, get_context, set_context, use_context
from lean_vllm.utils.loader import load_model

logger = logging.getLogger(__name__)

# How long a TP worker may wait for its next call; gloo's 30-minute default would kill an idle server.
CALL_TIMEOUT = timedelta(days=365)


def cudagraph_capture_sizes(max_num_seqs: int, max_num_batched_tokens: int) -> list[int]:
    """Return graph capture sizes using vLLM's default size schedule.

    Start with 1, 2, 4, then multiples of 8 below 256 and multiples of 16 from 256 onward. Limit the sizes to
    min(2 * max_num_seqs, 512, max_num_batched_tokens). Include the token budget itself if it fits this limit.
    Piecewise graphs use these sizes as token counts; full decode graphs also apply row and token limits.
    """
    top = min(max_num_seqs * 2, 512, max_num_batched_tokens)
    sizes = [size for size in (1, 2, 4) if size <= top]
    sizes += range(8, min(top + 1, 256), 8)
    sizes += range(256, top + 1, 16)
    if max_num_batched_tokens <= top:
        sizes.append(max_num_batched_tokens)
    return sorted(set(sizes))


class ModelRunner:
    """Run the model on one rank, after vLLM's Model Runner V2. See docs/model-runner.md.

    Request state stays on the device, and each step is queued without waiting for the one before.
    """

    proposer: MTPProposer | None = None  # set when speculative decoding is enabled
    num_speculative_tokens = 0
    graph_query_len = 1  # input tokens per row in a full decode graph: one current token plus any drafts
    decodes_latents = True  # whether every MLA backend can run decode attention on cached latents

    def __init__(self, config: Config, rank: int):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.vocab_size = hf_config.vocab_size
        self.device = dev.get_device()
        self.step_kind = "enforced"  # how the last step ran: see _step_kind
        model_cls = get_model_class(hf_config)
        self.graph_bs: list[int] = []  # captured full graph sizes, in sequence rows
        self.piecewise_bs: list[int] = []  # captured piecewise graph sizes, in tokens
        self.graphs: dict = {}
        self.graph_pool = None  # shared by full and piecewise graphs
        self.compile_backend: PiecewiseBackend | None = None  # holds the pieces and their graphs
        self.world_size = config.tensor_parallel_size
        self.rank = rank

        dist.init_process_group(
            dev.dist_backend(self.device), f"tcp://localhost:{config.dist_port}", world_size=self.world_size, rank=rank
        )
        if self.world_size > 1:
            # Send worker calls through a CPU group, independent of the model's device backend.
            self.call_group = dist.new_group(backend="gloo", timeout=CALL_TIMEOUT)
        dev.set_device(self.device, rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device(self.device)
        model_kwargs = {"enable_expert_parallel": True} if config.enable_expert_parallel else {}
        fp8_config = Fp8Config.from_hf_config(hf_config)
        if fp8_config is not None:
            check_device(self.device)
        with set_fp8_config(fp8_config):
            self.model = model_cls(hf_config, **model_kwargs)
        register_layers(self.model)  # attention ops need registered layers before warmup
        drafter = None
        if config.speculative is not None:
            # Keep the drafter separate so it can compile and capture graphs independently of the target model.
            with set_fp8_config(fp8_config):
                drafter = get_drafter_class(hf_config)(hf_config, config.enable_expert_parallel)
            register_layers(drafter)
        # Graph support depends on every attention backend, including the drafter's.
        layers = [module for module in self.model.modules() if isinstance(module, Attention)]
        if drafter is not None:
            layers += [module for module in drafter.modules() if isinstance(module, Attention)]
        if rank == 0:
            counts = Counter(layer.backend.get_name() for layer in layers)
            logger.info("attention backends: %s", ", ".join(f"{name} ({n} layers)" for name, n in counts.items()))
        # Keep each backend class once so its hook runs only once per full graph replay.
        self.attention_backends = list(dict.fromkeys(type(layer.backend) for layer in layers))
        self.decodes_latents = all(
            layer.backend.supports_mla_decode() for layer in layers if isinstance(layer, MLAAttention)
        )
        self.enforce_eager = (
            config.enforce_eager
            or self.device.type != "cuda"
            or not model_cls.supports_cuda_graph
            or not all(layer.backend.supports_cuda_graph() for layer in layers)
        )
        mode = "none" if self.enforce_eager else config.cudagraph_mode
        self.cudagraph_mode = self._cudagraph_mode(mode, layers)
        if rank == 0 and self.cudagraph_mode != mode:
            logger.info(
                "some attention layer cannot run in a full graph; cudagraph_mode is %r not %r",
                self.cudagraph_mode,
                mode,
            )
        for module in self.model.modules():
            if isinstance(module, MLAAttention):
                # Limit cached-latent expansion to the configured batch token budget.
                module.max_context_chunk = config.max_num_batched_tokens
        load_model(self.model, config.model)
        if self.cudagraph_mode != "none":
            self.compile_model()
        if drafter is not None:
            assert config.speculative is not None
            for module in drafter.modules():
                if isinstance(module, MLAAttention):
                    module.max_context_chunk = config.max_num_batched_tokens
            load_model(drafter, config.model)
            self.num_speculative_tokens = config.speculative.num_speculative_tokens
            self.proposer = MTPProposer(
                drafter,
                self.model.model.embed_tokens,
                self.model.compute_logits,
                self.num_speculative_tokens,
                self.block_size,
                config.max_model_len,
                self.device,
            )
            if self.cudagraph_mode != "none":
                self.proposer.compile(self.graph_pool)
        self.warmup_model()
        self.allocate_kv_cache()
        self.kv_connector = None
        if config.kv_transfer is not None:
            self.kv_connector = create_worker_connector(config, rank)
            self.kv_connector.register_kv_caches(self.kv_cache)
            self.kv_aggregator = KVOutputAggregator(self.world_size)
        if self.cudagraph_mode in FULL_MODES:
            self.capture_cudagraph()
            if self.proposer is not None:
                self.proposer.capture_cudagraphs(
                    self._decode_graph_sizes(), self._max_num_blocks(), self.graph_pool, self.attention_backends
                )
        if self.cudagraph_mode in PIECEWISE_MODES:
            self.capture_piecewise()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1 and rank > 0:
            self.loop()

    @staticmethod
    def _cudagraph_mode(mode: str, layers: list[Attention]) -> str:
        """Choose a graph mode supported by every attention layer.

        Full graphs include attention. If any layer cannot be captured, use piecewise graphs when the requested
        mode allows them; otherwise disable graphs. Piecewise graphs leave attention outside graph capture.
        """
        if mode in FULL_MODES and not all(layer.supports_full_cudagraph() for layer in layers):
            return "piecewise" if mode in PIECEWISE_MODES else "none"
        return mode

    def compile_model(self):
        """Set up model compilation with TorchInductor, PyTorch's optimizing compiler.

        The first warmup call traces the whole model and splits the graph at attention ops.
        TorchInductor compiles the pieces around attention; attention ops run without Inductor compilation.
        """
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.compile_backend = compile_piecewise(self.model, self.graph_pool)

    def warmup_model(self):
        # Allocated before warmup, so that the KV-cache budget leaves room for it.
        self.state = RequestState(
            # With async scheduling, finished requests hold rows until their last tokens reach the host.
            num_rows=2 * self.config.max_num_seqs,
            max_num_blocks=self._max_num_blocks(),
            num_speculative_tokens=self.num_speculative_tokens,
            vocab_size=self.vocab_size,
            device=self.device,
        )
        dev.empty_cache(self.device)
        dev.reset_peak_memory_stats(self.device)
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        self.run(StepInput.dummy(num_seqs, seq_len))
        self._dummy_sampler_run()
        # Dummy steps read no block tables, so compile the input kernel's other variant here.
        self._dummy_context(1, has_blocks=True)
        dev.empty_cache(self.device)

    def _dummy_context(self, num_tokens: int, has_blocks: bool = False) -> dict:
        """Return the attention context of one fresh prompt."""
        step = StepInput.dummy(1, num_tokens)
        step.is_dummy = not has_blocks
        context = self._prepare(step).context
        self._release(step)
        return context

    @torch.inference_mode()
    def _dummy_sampler_run(self):
        """Measure sampler memory with more logits rows than the prefill warmup may use.

        Each sequence needs one logits row plus one per draft token.
        """
        num_rows = self.config.max_num_seqs * (1 + self.num_speculative_tokens)
        num_rows = min(num_rows, self.config.max_num_batched_tokens)
        # Use random values because uninitialized hidden states could break the sampler.
        hidden_states = torch.rand(num_rows, self.config.hf_config.hidden_size)
        with set_context(False):  # no logits_indices, so compute logits for every hidden-state row
            logits = self.model.compute_logits(hidden_states)
        rows = torch.arange(num_rows)
        temperatures = torch.full((num_rows,), 0.5, dtype=torch.float32)
        seeds = torch.zeros(num_rows, dtype=torch.int64)
        # Exercise non-greedy top-k/top-p sampling, whose sort allocates values and indices for the full vocabulary.
        top_k = torch.full((num_rows,), logits.size(1) - 1, dtype=torch.int64)
        top_p = torch.full((num_rows,), 0.9, dtype=torch.float32)
        try:
            sample(logits, rows, rows, temperatures, seeds)  # also compile the kernel that scales by temperature
            sample(logits, rows, rows, temperatures, seeds, top_k, top_p)
        except torch.OutOfMemoryError as error:
            raise RuntimeError(
                f"out of memory warming up the sampler with {num_rows} rows; "
                "lower max_num_seqs or gpu_memory_utilization"
            ) from error

    def allocate_kv_cache(self):
        config = self.config
        # Ask each layer for its cache shape: per-head keys and values, or compressed MLA latents.
        layers = [module for module in self.model.modules() if isinstance(module, Attention)]
        if self.proposer is not None:  # drafter caches use the target model's block tables
            layers += [module for module in self.proposer.drafter.modules() if isinstance(module, Attention)]
        layout = config.kv_cache_layout
        block_numel = sum(math.prod(layer.kv_cache_shape(1, self.block_size)) for layer in layers)
        block_bytes = block_numel * config.hf_config.dtype.itemsize
        if config.num_kvcache_blocks <= 0:
            config.num_kvcache_blocks = dev.kvcache_bytes(self.device, config) // block_bytes
            if self.world_size > 1:
                # Free memory varies by rank, but the scheduler hands every rank the same block ids.
                num_blocks = torch.tensor(config.num_kvcache_blocks, dtype=torch.int64)
                dist.all_reduce(num_blocks, op=dist.ReduceOp.MIN)
                config.num_kvcache_blocks = int(num_blocks)
        assert config.num_kvcache_blocks > 0, "no memory left for the kv cache"
        self.kv_cache = [
            torch.empty(layer.kv_cache_shape(config.num_kvcache_blocks, self.block_size, layout)) for layer in layers
        ]
        for layer, cache in zip(layers, self.kv_cache):
            layer.bind_kv_cache(cache, layout)

    def loop(self):
        while True:
            call = [None, None]
            dist.broadcast_object_list(call, src=0, group=self.call_group)
            method_name, args = call
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            dist.broadcast_object_list([method_name, args], src=0, group=self.call_group)
        method = getattr(self, method_name, None)
        return method(*args)

    def exit(self):
        if self.kv_connector is not None:
            self.kv_connector.shutdown()
        if self.world_size > 1:
            dist.barrier()  # sync ranks
        if self.cudagraph_mode != "none":
            for piece in self.compile_backend.pieces:
                piece.graphs.clear()
            if self.proposer is not None:
                self.proposer.graphs.clear()
                if self.proposer.compile_backend is not None:
                    for piece in self.proposer.compile_backend.pieces:
                        piece.graphs.clear()
            del self.graphs, self.graph_pool
        dev.synchronize(self.device)  # wait for pending device work
        dist.destroy_process_group()  # close distributed communication

    @torch.inference_mode()
    def run(self, step: StepInput) -> SampledTokens:
        """Update request state, run the model, and sample. Return SampledTokens for the engine to fetch later."""
        with record_function("prepare_batch"):
            batch = self._prepare(step)
        with set_context(**batch.context):
            with record_function("run_model"):
                logits = self.run_model(batch.input_ids, batch.positions, batch.context["is_prefill"])
            with record_function("sample"):
                sampled = self._sample(logits, batch)
        if self.proposer is None:
            self._advance(batch, sampled)
            tokens = sampled
        else:
            with record_function("propose"):
                tokens = self._verify_and_propose(sampled, batch)
        if step.is_dummy:
            self._release(step)
        return SampledTokens(tokens, self.device)

    def _prepare(self, step: StepInput) -> InputBatch:
        self.state.update(step)
        return prepare_batch(step, self.state, self.block_size, self.decodes_latents)

    def _release(self, step: StepInput):
        for seq_id in step.seq_ids:
            self.state.release(seq_id)

    def _sample(self, logits: torch.Tensor, batch: InputBatch) -> torch.Tensor:
        """Sample one token per logits row. Every rank has the same logits and seeds, so all draw the same tokens."""
        state, rows = self.state, batch.sampling_state_rows_host
        truncate = bool(state.top_k.host[rows].any() or (state.top_p.host[rows] < 1).any())
        return sample(
            logits,
            batch.logits_state_rows,
            batch.logits_positions,
            state.temperature.tensor if state.temperature.host[rows].any() else None,
            state.seeds.tensor,
            state.top_k.tensor if truncate else None,
            state.top_p.tensor if truncate else None,
        )

    def _verify_and_propose(self, sampled: torch.Tensor, batch: InputBatch) -> torch.Tensor:
        """Return each sampling row's kept drafts and next token, then its drafts for the next step."""
        assert self.proposer is not None and batch.draft_inputs is not None
        verified, num_accepted, last_token_ids = verify_drafts(
            sampled,
            batch.logits_sampling_rows,
            batch.logits_columns,
            self.state.draft_token_ids[batch.sampling_state_rows],
            batch.num_draft_tokens,
        )
        drafts = self.proposer.propose(
            batch.draft_inputs, batch.context, self._hidden_states, num_accepted, last_token_ids
        )
        self._advance(batch, last_token_ids, drafts, batch.num_draft_tokens - num_accepted)
        return torch.cat([verified, drafts], dim=1)

    def _advance(
        self,
        batch: InputBatch,
        last_token_ids: torch.Tensor,
        drafts: torch.Tensor | None = None,
        num_rejected: torch.Tensor | None = None,
    ):
        """Record on the device what this step computed, for the next step to read."""
        state = self.state
        num_computed_tokens = state.num_computed_tokens.tensor
        num_computed_tokens.index_add_(0, batch.rows, batch.num_scheduled_tokens)
        state.last_token_ids.index_copy_(0, batch.sampling_state_rows, last_token_ids)
        if drafts is not None and num_rejected is not None:
            state.draft_token_ids.index_copy_(0, batch.sampling_state_rows, drafts)
            num_computed_tokens.index_add_(0, batch.sampling_state_rows, num_rejected, alpha=-1)

    def _step_kind(self, is_prefill: bool, num_tokens: int, query_len: int = 1) -> str:
        """Return "graph", "piecewise", or a label explaining why this step runs without a graph.

        Full graphs require a pure-decode batch with query_len equal to graph_query_len and a captured size
        large enough for the batch.
        """
        if self.cudagraph_mode == "none":
            return "enforced"
        if not is_prefill and self.cudagraph_mode in FULL_MODES and self.graph_bs:
            if query_len == self.graph_query_len and num_tokens <= self.graph_bs[-1] * query_len:
                return "graph"
        if self.cudagraph_mode in PIECEWISE_MODES and self._piecewise_bucket(num_tokens):
            return "piecewise"
        # Run without a graph. Label prefill and mixed batches "prefill", and pure-decode batches "decode".
        return "prefill" if is_prefill else "decode"

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        context = get_context()
        self.step_kind = self._step_kind(is_prefill, input_ids.size(0), context.decode_query_len)
        if self.compile_backend is not None and not self.compile_backend.pieces:  # the first call traces the model
            mark_dynamic_tokens(input_ids, positions)
        if self.step_kind == "graph":
            hidden_states = self._replay_full(input_ids, positions)
        elif self.step_kind == "piecewise":
            hidden_states = self._replay_piecewise(input_ids, positions)
        else:
            hidden_states = self.model(input_ids, positions)
        if self.proposer is not None:
            self._hidden_states = hidden_states  # inputs for the drafter after sampling
        return self.model.compute_logits(hidden_states)

    def _replay_full(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Replay a full-model graph for a pure-decode batch, including attention.

        Use the smallest captured batch size that fits.
        """
        graph_bs = smallest_fitting(self.graph_bs, input_ids.size(0) // self.graph_query_len)
        assert graph_bs is not None
        return replay_full_graph(
            self.graphs[graph_bs],
            self.graph_vars,
            get_context(),
            graph_bs,
            self.attention_backends,
            input_ids=input_ids,
            positions=positions,
        )

    def _piecewise_bucket(self, num_tokens: int) -> int | None:
        """Return the smallest captured bucket that fits, or None below the smallest or above the largest."""
        bucket = smallest_fitting(self.piecewise_bs, num_tokens)
        return None if bucket is None or num_tokens < self.piecewise_bs[0] else bucket

    def _replay_piecewise(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Pad inputs to a piecewise bucket and replay its graphs; attention runs eagerly on unpadded token rows."""
        num_tokens = input_ids.size(0)
        bucket = self._piecewise_bucket(num_tokens)
        assert bucket is not None
        input_ids, positions = pad_to_bucket(
            self.piecewise_vars, bucket, get_context(), input_ids=input_ids, positions=positions
        )
        return self.model(input_ids, positions)[:num_tokens]

    def kv_connector_step(self, metadata: KVConnectorMetadata) -> KVConnectorOutput | None:
        """Start KV loads, make outgoing blocks available, and collect completed transfers across ranks.

        Rank 0 reports transfers completed on every rank; other ranks return None.
        """
        assert self.kv_connector is not None
        self.kv_connector.start_load_kv(metadata)
        output = self.kv_connector.get_finished()
        if self.world_size == 1:
            return output
        outputs: list | None = [None] * self.world_size if self.rank == 0 else None
        dist.gather_object(output, outputs, dst=0, group=self.call_group)
        return self.kv_aggregator.aggregate(outputs) if outputs is not None else None

    def _decode_graph_sizes(self) -> list[int]:
        """Return candidate full decode graph sizes in sequence rows, capped at max_num_seqs."""
        config = self.config
        sizes = cudagraph_capture_sizes(config.max_num_seqs, config.max_num_batched_tokens)
        return [size for size in sizes if size <= config.max_num_seqs]

    def _max_num_blocks(self) -> int:
        """Return the block-table width needed for max_model_len plus speculative token slots.

        Include the extra slots because a row may still hold blocks allocated for rejected drafts.
        """
        return (self.config.max_model_len + self.num_speculative_tokens + self.block_size - 1) // self.block_size

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        # Capture 1 + num_speculative_tokens queries per row, as in vLLM's uniform_decode_query_len.
        # Steps with a different query length need a piecewise graph or must run without a graph.
        q = self.graph_query_len = 1 + self.num_speculative_tokens
        self.graph_bs = [bs for bs in self._decode_graph_sizes() if bs * q <= config.max_num_batched_tokens]
        if not self.graph_bs:
            return
        self.graph_vars = graph_vars = full_graph_buffers(
            self.graph_bs[-1],
            q,
            self._max_num_blocks(),
            config.max_model_len,
            hf_config.hidden_size,
            hf_config.dtype,
            self.device,
        )
        for bs in reversed(self.graph_bs):
            with set_context(
                False,
                slot_mapping=graph_vars["slot_mapping"][: bs * q],
                context_lens=graph_vars["context_lens"][:bs],
                block_tables=graph_vars["block_tables"][:bs],
                full_graph_size=bs,
            ) as context:
                run = partial(self._full_graph_pass, context, bs * q)
                run()  # warm up the model and create FlashInfer plans if that backend is in use
                # Clear the MLA schedule created during warmup so capture allocates it in the graph's pool.
                # Otherwise the graph could keep pointers to freed memory.
                context.mla_decode_metadata = None
                self.graphs[bs] = self._capture(run, self.graph_pool)

    def _full_graph_pass(self, context: Context, num_tokens: int) -> None:
        """Run the model on graph buffers using the same context for warmup and capture.

        Reusing the context lets capture find the backend plans created during warmup.
        """
        graph_vars = self.graph_vars
        with use_context(context):
            input_ids, positions = graph_vars["input_ids"][:num_tokens], graph_vars["positions"][:num_tokens]
            graph_vars["outputs"][:num_tokens] = self.model(input_ids, positions)

    _capture = staticmethod(capture_graph)

    @torch.inference_mode()
    def capture_piecewise(self):
        """Run each bucket from largest to smallest, capturing each piece's graph for that bucket."""
        self.piecewise_bs = cudagraph_capture_sizes(self.config.max_num_seqs, self.config.max_num_batched_tokens)
        largest = self.piecewise_bs[-1]
        input_ids = torch.zeros(largest, dtype=torch.int64)
        positions = torch.zeros(largest, dtype=torch.int64)
        self.piecewise_vars = dict(input_ids=input_ids, positions=positions)
        for size in reversed(self.piecewise_bs):
            # Run attention eagerly between graph pieces, using a fresh prompt with cache writes disabled.
            context = self._dummy_context(size)
            context["slot_mapping"] = torch.full((size,), -1, dtype=torch.int32)
            with set_context(**context, piecewise_size=size):
                self.model(input_ids[:size], positions[:size])
                if self.proposer is not None:  # the drafter's first pass uses the target's batch and bucket sizes
                    self.proposer.capture_piecewise(size)
            torch.cuda.synchronize()
