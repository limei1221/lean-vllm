import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from lean_vllm import envs
from lean_vllm.layers import fused_moe
from lean_vllm.layers.activation import SiluAndMul
from lean_vllm.layers.fp8 import (
    FP8_DTYPE,
    block_range,
    cdiv,
    check_block_k,
    dequantize_block_fp8,
    fake_quant_fp8,
    fp8_linear,
    get_fp8_config,
)
from lean_vllm.layers.linear import divide

silu_and_mul = SiluAndMul()
_aux_stream: torch.cuda.Stream | None = None


def aux_stream() -> torch.cuda.Stream:
    """Return the process's shared-expert stream, created on first use, which warmup reaches before graph capture."""
    global _aux_stream
    if _aux_stream is None:
        _aux_stream = torch.cuda.Stream()
    return _aux_stream


def shared_mlp(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    act_fn,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
) -> torch.Tensor:
    """Run the shared experts as one gated MLP, with fp8 weights when scales are given.

    With tensor-parallel weights, the output is a partial sum, reduced together with the routed experts' output.
    """

    def linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
        return F.linear(x, weight) if scale is None else fp8_linear(x, weight, scale, *block_shape)  # type: ignore[misc]

    return linear(act_fn(linear(x, gate_up, gate_up_scale)), down, down_scale)


def determine_expert_map(ep_size: int, ep_rank: int, num_experts: int) -> tuple[int, torch.Tensor | None]:
    """Assign consecutive expert IDs to each rank, giving the first ranks one extra expert if needed.

    Return the local expert count and a map from global IDs to local IDs, with -1 for experts on other ranks.
    The map is None when there is only one rank.
    """
    if ep_size == 1:
        return num_experts, None
    base, remainder = divmod(num_experts, ep_size)
    local_num_experts = base + 1 if ep_rank < remainder else base
    start = ep_rank * base + min(ep_rank, remainder)
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device="cpu")
    expert_map[start : start + local_num_experts] = torch.arange(local_num_experts, dtype=torch.int32, device="cpu")
    return local_num_experts, expert_map


def torch_experts(
    x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    quant_group: int = 0,
) -> torch.Tensor:
    """Group token-expert pairs for two matrix multiplies, then sum their weighted outputs for each token.

    A nonzero quant_group rounds each multiply's input through fp8 in groups of that size, as the fp8 kernel does.
    """
    num_experts, top_k = gate_up_proj.size(0), topk_ids.size(1)
    quant = (lambda a: fake_quant_fp8(a, quant_group)) if quant_group else (lambda a: a)
    if expert_map is not None:
        # Map other ranks' experts to num_experts so their rows sort after all local experts' rows.
        topk_ids = expert_map[topk_ids]
        topk_ids = topk_ids.masked_fill(topk_ids < 0, num_experts)
    expert_ids, order = topk_ids.flatten().sort()
    token_ids = order // top_k
    # End of each expert's rows; searchsorted, unlike bincount, does not sync.
    experts = torch.arange(num_experts, device=x.device, dtype=expert_ids.dtype)
    offsets = torch.searchsorted(expert_ids, experts, right=True).to(torch.int32)
    h = F.grouped_mm(quant(x)[token_ids], gate_up_proj.transpose(1, 2), offs=offsets)
    h = F.grouped_mm(quant(silu_and_mul(h)), down_proj.transpose(1, 2), offs=offsets)
    h = h * topk_weights.flatten()[order].unsqueeze(1).to(h.dtype)
    if expert_map is not None:
        # grouped_mm leaves rows past the last offset undefined.
        h = torch.where((expert_ids < num_experts).unsqueeze(1), h, 0)
    return torch.zeros_like(x).index_add_(0, token_ids, h)


def torch_select_experts(
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    scaling: float,
    num_groups: int = 1,
    topk_group: int = 1,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score experts, optionally limit selection to the best groups, then return top-k weights and int32 IDs.

    The correction bias affects which experts are selected; weights come from the scores without that bias.
    """
    scores = router_logits.softmax(dim=-1) if scoring_func == "softmax" else router_logits.sigmoid()
    # scores: [N, E]
    choice = scores if e_score_correction_bias is None else scores + e_score_correction_bias
    if num_groups > 1:
        # Only experts in the topk_group best groups stay eligible.
        num_token = choice.size(0)
        grouped = choice.view(num_token, num_groups, -1)
        if e_score_correction_bias is None:
            group_scores = grouped.max(dim=-1).values  # [N, G]
        else:  # With a correction bias, a group's score is the sum of its two highest expert scores.
            group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)  # [N, G]
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]  # [N, topk_group]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1).expand(num_token, num_groups, choice.size(-1) // num_groups).reshape(num_token, -1)
        )  # [N, E]
        choice = choice.masked_fill(~score_mask.bool(), float("-inf"))  # [N, E]
    topk_ids = torch.topk(choice, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if scaling != 1.0:
        topk_weights = topk_weights * scaling
    return topk_weights, topk_ids.to(torch.int32)


# The Triton path combines scoring, expert selection, and weight scaling in one kernel launch.
@torch.library.custom_op("lean_vllm::select_experts", mutates_args=())
def select_experts(
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    scaling: float,
    num_groups: int,
    topk_group: int,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    args = (router_logits, top_k, renormalize, scaling, num_groups, topk_group, scoring_func, e_score_correction_bias)
    if fused_moe.use_triton(router_logits):
        return fused_moe.topk_softmax(*args)
    return torch_select_experts(*args)


@select_experts.register_fake
def _(
    router_logits: torch.Tensor,
    top_k: int,
    renormalize: bool,
    scaling: float,
    num_groups: int,
    topk_group: int,
    scoring_func: str = "softmax",
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (router_logits.size(0), top_k)
    return router_logits.new_empty(shape, dtype=torch.float32), router_logits.new_empty(shape, dtype=torch.int32)


# Keep this op opaque to torch.compile so Triton can choose its launch configuration for each batch size.
@torch.library.custom_op("lean_vllm::moe_experts", mutates_args=())
def moe_experts(
    x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    shared_gate_up: torch.Tensor | None = None,
    shared_down: torch.Tensor | None = None,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    shared_gate_up_scale: torch.Tensor | None = None,
    shared_down_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
) -> torch.Tensor:
    """Run the routed experts and add the shared experts' output when their weights are provided.

    With block_shape, every weight is fp8 with block scales.
    """
    shared_scales = (shared_gate_up_scale, shared_down_scale, block_shape)
    if not fused_moe.use_triton(x):
        quant_group = 0
        if block_shape is not None:  # dequantize the weights; torch_experts rounds the activations
            block_n, quant_group = block_shape
            gate_up_proj = dequantize_block_fp8(gate_up_proj, gate_up_scale, block_n, quant_group, x.dtype)  # type: ignore[arg-type]
            down_proj = dequantize_block_fp8(down_proj, down_scale, block_n, quant_group, x.dtype)  # type: ignore[arg-type]
        out = torch_experts(x, gate_up_proj, down_proj, topk_weights, topk_ids, expert_map, quant_group)
        if shared_gate_up is not None and shared_down is not None:
            out = out + shared_mlp(x, shared_gate_up, shared_down, silu_and_mul, *shared_scales)
        return out
    has_shared = shared_gate_up is not None
    # Small batches may leave GPU capacity for shared experts to run alongside routed experts on another stream.
    overlap = has_shared and x.size(0) <= envs.LEAN_VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
    if overlap:
        stream, current = aux_stream(), torch.cuda.current_stream()
        stream.wait_stream(current)
        # No record_stream needed: the current stream waits on this one before x or shared can be freed.
        with torch.cuda.stream(stream):
            shared = shared_mlp(x, shared_gate_up, shared_down, fused_moe.silu_and_mul, *shared_scales)  # type: ignore[arg-type]
    out = fused_moe.fused_experts(
        x,
        gate_up_proj,
        down_proj,
        topk_weights,
        topk_ids,
        fused_moe.silu_and_mul,
        expert_map,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
        block_shape=block_shape,
    )
    if overlap:
        current.wait_stream(stream)
    elif has_shared:
        shared = shared_mlp(x, shared_gate_up, shared_down, fused_moe.silu_and_mul, *shared_scales)  # type: ignore[arg-type]
    if has_shared:
        out += shared
    return out


@moe_experts.register_fake
def _(
    x: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    shared_gate_up: torch.Tensor | None = None,
    shared_down: torch.Tensor | None = None,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    shared_gate_up_scale: torch.Tensor | None = None,
    shared_down_scale: torch.Tensor | None = None,
    block_shape: list[int] | None = None,
) -> torch.Tensor:
    return torch.empty_like(x)


class FusedMoE(nn.Module):
    """Run routed experts with weights stacked by projection and two grouped matrix multiplies.

    Use Triton kernels from `fused_moe.py` when enabled on CUDA, and `grouped_mm` otherwise.
    Tensor parallelism splits each expert's intermediate dimension across ranks. Expert parallelism assigns
    whole experts to each rank. Both modes combine the ranks' partial outputs with one all-reduce.
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        enable_expert_parallel: bool = False,
    ):
        super().__init__()
        rank, world_size = dist.get_rank(), dist.get_world_size()
        use_ep = enable_expert_parallel and world_size > 1
        self.tp_rank, self.tp_size = (0, 1) if use_ep else (rank, world_size)
        self.ep_rank, self.ep_size = (rank, world_size) if use_ep else (0, 1)
        self.num_experts = num_experts  # global count; the weight tensors hold only this rank's experts
        self.top_k = top_k
        self.intermediate_size = divide(intermediate_size, self.tp_size)
        self.local_num_experts, expert_map = determine_expert_map(self.ep_size, self.ep_rank, num_experts)
        self.local_expert_ids = expert_map.tolist() if expert_map is not None else None  # global-to-local map
        gate_up_shape = (self.local_num_experts, 2 * self.intermediate_size, hidden_size)
        down_shape = (self.local_num_experts, hidden_size, self.intermediate_size)
        self.fp8 = get_fp8_config()
        if self.fp8 is None:
            self.gate_up_proj = nn.Parameter(torch.empty(gate_up_shape))
            self.down_proj = nn.Parameter(torch.empty(down_shape))
        else:
            check_block_k("gate_up_proj", hidden_size, self.fp8.block_k)
            check_block_k("down_proj", self.intermediate_size, self.fp8.block_k)
            self.gate_up_proj = nn.Parameter(torch.empty(gate_up_shape, dtype=FP8_DTYPE), requires_grad=False)
            self.down_proj = nn.Parameter(torch.empty(down_shape, dtype=FP8_DTYPE), requires_grad=False)
            # One fp32 scale per block_n x block_k tile of each expert, loaded from the experts' weight_scale_inv.
            blocks = (self.fp8.block_n, self.fp8.block_k)
            self.gate_up_proj_scale_inv = nn.Parameter(
                torch.empty(self.local_num_experts, *map(cdiv, gate_up_shape[1:], blocks), dtype=torch.float32),
                requires_grad=False,
            )
            self.down_proj_scale_inv = nn.Parameter(
                torch.empty(self.local_num_experts, *map(cdiv, down_shape[1:], blocks), dtype=torch.float32),
                requires_grad=False,
            )
            self.gate_up_proj_scale_inv.weight_loader = self.weight_loader  # type: ignore[attr-defined]
            self.down_proj_scale_inv.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        self.gate_up_proj.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        self.down_proj.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        if expert_map is not None:
            expert_map = expert_map.to(self.gate_up_proj.device)
        self.register_buffer("expert_map", expert_map, persistent=False)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: tuple[int, str]):
        expert_id, proj = shard_id
        if self.local_expert_ids is not None:
            expert_id = self.local_expert_ids[expert_id]
            if expert_id == -1:  # another rank's expert
                return
        # A scale holds one entry per block_n x block_k tile, so map weight indices to whole blocks.
        block_n, block_k = (1, 1)
        if self.fp8 is not None and param is not self.gate_up_proj and param is not self.down_proj:
            block_n, block_k = self.fp8.block_n, self.fp8.block_k
        size = self.intermediate_size
        if proj == "down_proj":
            param.data[expert_id].copy_(loaded_weight.narrow(1, *block_range(self.tp_rank * size, size, block_k)))
            return
        offset = 0 if proj == "gate_proj" else size
        shard = loaded_weight.narrow(0, *block_range(self.tp_rank * size, size, block_n))
        param.data[expert_id].narrow(0, *block_range(offset, size, block_n)).copy_(shard)

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_gate_up: torch.Tensor | None = None,
        shared_down: torch.Tensor | None = None,
        shared_gate_up_scale: torch.Tensor | None = None,
        shared_down_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add any shared-expert output before reducing the combined output across ranks, if needed."""
        fp8: tuple = ()
        if self.fp8 is not None:
            block_shape = [self.fp8.block_n, self.fp8.block_k]
            fp8 = (
                self.gate_up_proj_scale_inv,
                self.down_proj_scale_inv,
                shared_gate_up_scale,
                shared_down_scale,
                block_shape,
            )
        out = torch.ops.lean_vllm.moe_experts(
            x,
            self.gate_up_proj,
            self.down_proj,
            topk_weights,
            topk_ids,
            self.expert_map,
            shared_gate_up,
            shared_down,
            *fp8,
        )
        if self.tp_size > 1 or self.ep_size > 1:
            dist.all_reduce(out)
        return out
