import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from lean_vllm.layers.attention import MLAAttention
from lean_vllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from lean_vllm.layers.fp8 import dequantize_block_fp8
from lean_vllm.layers.layernorm import RMSNorm
from lean_vllm.layers.linear import (
    ColumnParallelLinear,
    MergedReplicatedLinear,
    ReplicatedLinear,
    RowParallelLinear,
    divide,
)
from lean_vllm.layers.moe import FusedMoE
from lean_vllm.layers.rotary_embedding import get_rope, rope_config, yarn_get_mscale
from lean_vllm.models.qwen3 import Qwen3MLP as DeepseekV2MLP  # the same gated silu MLP

# T = num_tokens, H = hidden_size, N = num_local_heads, L = kv_lora_rank,
# P = qk_nope_head_dim, R = qk_rope_head_dim, V = v_head_dim, n = number of latents expanded


class DeepseekV2Attention(nn.Module):
    """MLA: expand keys and values from a low-rank latent, with a separate rope key shared across heads."""

    def __init__(
        self,
        config: PretrainedConfig,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_local_heads = divide(self.num_heads, tp_size)
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        bias = getattr(config, "attention_bias", False)

        if self.q_lora_rank is None:
            self.q_proj = ColumnParallelLinear(hidden_size, self.num_heads * self.qk_head_dim, bias=False)
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=bias
            )
        else:
            # q_a_proj and kv_a_proj_with_mqa share an input, so combine them into one matrix multiply
            self.fused_qkv_a_proj = MergedReplicatedLinear(
                hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=bias,
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = ColumnParallelLinear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = RowParallelLinear(self.num_heads * self.v_head_dim, hidden_size, bias=bias)

        rope_theta, rope_scaling = rope_config(config)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            rotary_dim=self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            base=rope_theta,
            is_neox_style=False,
            rope_scaling=rope_scaling,
        )
        self.scaling = self.qk_head_dim**-0.5
        mscale_all_dim = rope_scaling.get("mscale_all_dim", False)
        if mscale_all_dim:  # apply YaRN's attention score scaling
            scaling_factor = rope_scaling["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            self.scaling = self.scaling * mscale * mscale
        self._latent_projections: tuple[torch.Tensor, torch.Tensor] | None = None  # set once the weights load
        self.mla_attn = MLAAttention(
            self.num_local_heads,
            self.qk_head_dim,
            self.v_head_dim,
            self.scaling,
            self.kv_lora_rank + self.qk_rope_head_dim,
            self.expand,
            self.latent_projections,
        )

    def expand(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys [n, N, P + R] and values [n, N, V] from cached latents [n, L + R]."""
        kv_c_normed, k_pe = latent.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_b_proj(kv_c_normed).view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = k_nope.new_empty((*k_nope.shape[:-1], self.qk_head_dim))  # [n, N, P + R]
        k[..., : self.qk_nope_head_dim] = k_nope
        k[..., self.qk_nope_head_dim :] = k_pe.unsqueeze(1)  # broadcast the shared rope key to every head
        return k, v

    def latent_projections(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-head views of kv_b_proj for attention in latent space: W_UK_T [N, P, L] and W_UV [N, L, V]."""
        if self._latent_projections is not None:
            return self._latent_projections
        weight, fp8 = self.kv_b_proj.weight, self.kv_b_proj.fp8
        if fp8 is not None:  # decode multiplies by these in the model dtype, so dequantize once, as vLLM does
            dtype = self.kv_a_layernorm.weight.dtype
            weight = dequantize_block_fp8(weight, self.kv_b_proj.weight_scale_inv, fp8.block_n, fp8.block_k, dtype)
        kv_b_proj_weight = weight.T.view(
            self.kv_lora_rank,
            self.num_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        W_UK, W_UV = kv_b_proj_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        # [L, N, P] -> [N, P, L] and [L, N, V] -> [N, L, V]
        return W_UK.permute(1, 2, 0), W_UV.transpose(0, 1)

    def process_weights_after_loading(self):
        """Cache projection views after loading so each step can reuse them without copying weight data.

        With fp8 weights, cache dequantized copies instead.
        """
        self._latent_projections = None
        self._latent_projections = self.latent_projections()

    def project(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the query and the latent that attention will store in the KV cache."""
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
            kv_lora = self.kv_a_proj_with_mqa(hidden_states)
        else:
            q_c, kv_lora = self.fused_qkv_a_proj(hidden_states).split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            q = self.q_b_proj(self.q_a_layernorm(q_c))
        q = q.view(-1, self.num_local_heads, self.qk_head_dim)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c)
        k_pe = k_pe.unsqueeze(1)  # add head dim of 1
        q[..., self.qk_nope_head_dim :], k_pe = self.rotary_emb(positions, q[..., self.qk_nope_head_dim :], k_pe)
        # Cache the normalized latent and rope key so expansion need not repeat normalization or rope.
        # q: [T, N, P + R], latent: [T, L + R]
        return q, torch.cat([kv_c_normed, k_pe.squeeze(1)], dim=-1)

    def combine(self, attn_out: torch.Tensor) -> torch.Tensor:
        """Merge local attention heads and project back to the model's hidden size."""
        # [T, N, V] -> [T, N * V] -> [T, H]
        return self.o_proj(attn_out.view(-1, self.num_local_heads * self.v_head_dim))


class DeepseekV2MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        enable_expert_parallel: bool = False,
    ) -> None:
        super().__init__()
        # transformers' V3 config has neither field, so a missing topk_method means V3's noaux_tc;
        # a missing scoring_func is sigmoid under noaux_tc and softmax otherwise.
        self.topk_method = getattr(config, "topk_method", "noaux_tc")
        self.scoring_func = getattr(config, "scoring_func", "sigmoid" if self.topk_method == "noaux_tc" else "softmax")
        assert self.topk_method in ("greedy", "group_limited_greedy", "noaux_tc"), (
            f"unsupported topk_method {self.topk_method!r}"
        )
        assert self.scoring_func in ("softmax", "sigmoid"), f"unsupported scoring_func {self.scoring_func!r}"
        self.top_k = config.num_experts_per_tok
        self.num_expert_group = config.n_group
        self.topk_group = config.topk_group
        self.renormalize = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(config.hidden_size, config.n_routed_experts, bias=False, quantize=False)
        self.gate.weight.data = self.gate.weight.data.float()  # keep router weights in fp32 to avoid casting each step
        if self.topk_method == "noaux_tc":
            # V3's balancing bias affects expert selection, but not the weights used to combine expert outputs.
            self.gate.e_score_correction_bias = nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
        self.experts = FusedMoE(
            config.n_routed_experts,
            self.top_k,
            config.hidden_size,
            config.moe_intermediate_size,
            enable_expert_parallel,
        )
        self.shared_experts = None
        if config.n_shared_experts:
            # Store weights here; FusedMoE adds shared and routed expert outputs before any all-reduce.
            self.shared_experts = DeepseekV2MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                config.hidden_act,
            )

    def route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Compute router logits in fp32, as transformers does, from hidden_states [tokens, hidden_size].
        router_logits = F.linear(hidden_states.float(), self.gate.weight)
        grouped = self.topk_method != "greedy"
        return torch.ops.lean_vllm.select_experts(
            router_logits,
            self.top_k,
            self.renormalize,
            float(self.routed_scaling_factor),
            self.num_expert_group if grouped else 1,
            self.topk_group if grouped else 1,
            self.scoring_func,
            getattr(self.gate, "e_score_correction_bias", None),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = self.shared_experts
        shared_weights: tuple = ()
        if shared is not None:
            gate_up, down = shared.gate_up_proj, shared.down_proj
            shared_weights = (gate_up.weight, down.weight)
            if gate_up.fp8 is not None:
                shared_weights += (gate_up.weight_scale_inv, down.weight_scale_inv)
        return self.experts(hidden_states, *self.route(hidden_states), *shared_weights)


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int,
        enable_expert_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = DeepseekV2Attention(config)
        moe_layer_freq = getattr(config, "moe_layer_freq", None) or 1
        is_moe_layer = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        )
        if is_moe_layer:
            self.mlp: DeepseekV2MoE | DeepseekV2MLP = DeepseekV2MoE(config, enable_expert_parallel)
        else:
            self.mlp = DeepseekV2MLP(config.hidden_size, config.intermediate_size, config.hidden_act)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def pre_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare the query, latent, and residual; touches no KV cache, so it is CUDA-graph capturable."""
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        return self.self_attn.project(positions, hidden_states) + (residual,)

    def post_attention(
        self,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the output projection, residual update, normalization, and MLP; capturable for the same reason."""
        hidden_states = self.self_attn.combine(attn_out)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, latent, residual = self.pre_attention(positions, hidden_states, residual)
        return self.post_attention(self.self_attn.mla_attn(q, latent), residual)


class DeepseekV2Model(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        enable_expert_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DeepseekV2DecoderLayer(config, i, enable_expert_parallel) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


def packed_modules_mapping(config: PretrainedConfig) -> dict[str, tuple[str, int]]:
    """Map checkpoint projection names to fused module names and shard indices."""
    mapping = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    if config.q_lora_rank is not None:
        mapping["q_a_proj"] = ("fused_qkv_a_proj", 0)
        mapping["kv_a_proj_with_mqa"] = ("fused_qkv_a_proj", 1)
    return mapping


class DeepseekV2ForCausalLM(nn.Module):
    supports_cuda_graph = True
    supports_expert_parallel = True

    def __init__(
        self,
        config: PretrainedConfig,
        enable_expert_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.packed_modules_mapping = packed_modules_mapping(config)
        # Skip multi-token prediction layers after the last decoder layer; the drafter loads them separately.
        self.skipped_weight_prefixes = tuple(
            f"model.layers.{config.num_hidden_layers + i}."
            for i in range(getattr(config, "num_nextn_predict_layers", None) or 0)
        )
        self.model = DeepseekV2Model(config, enable_expert_parallel)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)


class DeepseekV3ForCausalLM(DeepseekV2ForCausalLM):
    """Reuse V2's layers with config-driven routing; V3 uses noaux_tc with sigmoid scores."""
