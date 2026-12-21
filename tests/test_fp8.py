"""Block-quantized fp8 weights: quantization, sharded loading, and whole models against their dequantized selves.

On the CPU, fp8 layers dequantize and multiply in fp32, rounding activations through fp8 as the CUDA kernels do;
the Triton kernels are checked against that path on a GPU.
"""

import json

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from test_deepseek_v2 import row, runner, step, tiny_config  # noqa: F401
from torch import nn
from transformers import AutoConfig, Qwen3Config
from transformers import DeepseekV3ForCausalLM as HFDeepseekV3ForCausalLM
from transformers import Qwen3ForCausalLM as HFQwen3ForCausalLM

from lean_vllm.layers import fp8
from lean_vllm.layers.fp8 import (
    FP8_DTYPE,
    FP8_MAX,
    Fp8Config,
    dequantize_block_fp8,
    fake_quant_fp8,
    fp8_linear,
    per_token_group_quant_fp8_torch,
    quantize_block_fp8,
    set_fp8_config,
)
from lean_vllm.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from lean_vllm.layers.moe import FusedMoE
from lean_vllm.models import get_model_class
from lean_vllm.models.deepseek_mtp import DeepSeekMTP
from lean_vllm.utils.loader import load_model

BLOCK = 8  # small enough that every tiny layer spans several blocks
CONFIG = Fp8Config(BLOCK, BLOCK)


def tp_rank(monkeypatch, rank: int, size: int):
    """Build layers as one rank of a tensor-parallel group, without a process group."""
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: size)


def dequantized(layer) -> torch.Tensor:
    return dequantize_block_fp8(layer.weight, layer.weight_scale_inv, BLOCK, BLOCK, torch.float32)


class TestQuantization:
    def test_a_block_round_trip_stays_within_fp8_precision(self):
        weight = torch.randn(3, 20, 13)  # neither dimension a whole number of blocks
        w_q, scale = quantize_block_fp8(weight, BLOCK, BLOCK)
        assert w_q.dtype == FP8_DTYPE and scale.shape == (3, 3, 2)
        # e4m3 keeps 3 mantissa bits: half an ulp is 1/16 of the value.
        torch.testing.assert_close(
            dequantize_block_fp8(w_q, scale, BLOCK, BLOCK, torch.float32), weight, rtol=1 / 16, atol=1e-6
        )

    def test_each_group_scales_its_absmax_to_fp8_max(self):
        x = torch.randn(5, 4 * BLOCK)
        x_q, x_s = per_token_group_quant_fp8_torch(x, BLOCK)
        assert x_s.shape == (5, 4)
        assert torch.equal(x_q.float().abs().unflatten(-1, (4, BLOCK)).amax(-1), torch.full((5, 4), FP8_MAX))
        torch.testing.assert_close(fake_quant_fp8(x, BLOCK), x, rtol=1 / 16, atol=1e-6)

    def test_a_linear_multiplies_the_rounded_input_by_the_dequantized_weight(self):
        x, weight, bias = torch.randn(6, 24), torch.randn(20, 24), torch.randn(20)
        w_q, scale = quantize_block_fp8(weight, BLOCK, BLOCK)
        want = F.linear(fake_quant_fp8(x, BLOCK), dequantize_block_fp8(w_q, scale, BLOCK, BLOCK, torch.float32), bias)
        torch.testing.assert_close(fp8_linear(x, w_q, scale, BLOCK, BLOCK, bias), want)

    def test_a_strided_input_quantizes_as_a_contiguous_one(self):
        """kv_b_proj reads the latent's first columns, a view with a wider row stride."""
        latent, (w_q, scale) = torch.randn(6, 24), quantize_block_fp8(torch.randn(20, 16), BLOCK, BLOCK)
        torch.testing.assert_close(
            fp8_linear(latent[:, :16], w_q, scale, BLOCK, BLOCK),
            fp8_linear(latent[:, :16].contiguous(), w_q, scale, BLOCK, BLOCK),
        )


class TestConfig:
    def base(self, **overrides) -> dict:
        return (
            dict(quant_method="fp8", fmt="e4m3", activation_scheme="dynamic", weight_block_size=[128, 128]) | overrides
        )

    def test_block_fp8_is_read(self):
        assert Fp8Config.from_hf_config(Qwen3Config(quantization_config=self.base())) == Fp8Config(128, 128)

    def test_an_unquantized_checkpoint_has_no_config(self):
        assert Fp8Config.from_hf_config(Qwen3Config()) is None

    @pytest.mark.parametrize(
        "overrides, message",
        [
            (dict(quant_method="awq"), "unsupported quantization"),
            (dict(weight_block_size=None), "per-tensor"),
            (dict(activation_scheme="static"), "static activation"),
            (dict(fmt="e5m2"), "e4m3"),
        ],
    )
    def test_what_lean_vllm_cannot_run_is_refused(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            Fp8Config.from_hf_config(Qwen3Config(quantization_config=self.base(**overrides)))


def quantized(*shape) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A random weight as a checkpoint stores it, and its dequantized value."""
    w_q, scale = quantize_block_fp8(torch.randn(*shape), BLOCK, BLOCK)
    return w_q, scale, dequantize_block_fp8(w_q, scale, BLOCK, BLOCK, torch.float32)


@pytest.mark.parametrize("rank", [0, 1])
class TestShardedLoading:
    """Each of two ranks holds whole blocks of the weight and their scales; dequantized, the rank's slice."""

    def test_column_parallel(self, monkeypatch, rank):
        tp_rank(monkeypatch, rank, 2)
        w_q, scale, full = quantized(32, 24)
        with set_fp8_config(CONFIG):
            layer = ColumnParallelLinear(24, 32)
        layer.weight.weight_loader(layer.weight, w_q)
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale)
        assert torch.equal(dequantized(layer), full.chunk(2, 0)[rank])

    def test_row_parallel(self, monkeypatch, rank):
        tp_rank(monkeypatch, rank, 2)
        w_q, scale, full = quantized(20, 32)
        with set_fp8_config(CONFIG):
            layer = RowParallelLinear(32, 20)
        layer.weight.weight_loader(layer.weight, w_q)
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale)
        assert torch.equal(dequantized(layer), full.chunk(2, 1)[rank])

    def test_merged_column_parallel(self, monkeypatch, rank):
        tp_rank(monkeypatch, rank, 2)
        (gate_q, gate_s, gate), (up_q, up_s, up) = quantized(32, 24), quantized(32, 24)
        with set_fp8_config(CONFIG):
            layer = MergedColumnParallelLinear(24, [32, 32])
        for shard, (w_q, scale) in enumerate([(gate_q, gate_s), (up_q, up_s)]):
            layer.weight.weight_loader(layer.weight, w_q, shard)
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale, shard)
        assert torch.equal(dequantized(layer), torch.cat([gate.chunk(2)[rank], up.chunk(2)[rank]]))

    def test_qkv_parallel(self, monkeypatch, rank):
        tp_rank(monkeypatch, rank, 2)
        weights = {
            "q": quantized(32, 16),
            "k": quantized(16, 16),
            "v": quantized(16, 16),
        }  # heads of 8, 4 and 2 of them
        with set_fp8_config(CONFIG):
            layer = QKVParallelLinear(16, 8, 4, 2)
        for shard, (w_q, scale, _) in weights.items():
            layer.weight.weight_loader(layer.weight, w_q, shard)
            layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale, shard)
        assert torch.equal(dequantized(layer), torch.cat([full.chunk(2)[rank] for _, _, full in weights.values()]))

    def test_fused_moe(self, monkeypatch, rank):
        tp_rank(monkeypatch, rank, 2)
        with set_fp8_config(CONFIG):
            moe = FusedMoE(num_experts=2, top_k=1, hidden_size=16, intermediate_size=32)
        want_gate_up, want_down = [], []
        for expert in range(2):
            gate, up, down = quantized(32, 16), quantized(32, 16), quantized(16, 32)
            for proj, (w_q, scale, _) in zip(["gate_proj", "up_proj", "down_proj"], [gate, up, down]):
                weight, weight_scale = (
                    (moe.down_proj, moe.down_proj_scale_inv)
                    if proj == "down_proj"
                    else (moe.gate_up_proj, moe.gate_up_proj_scale_inv)
                )
                weight.weight_loader(weight, w_q, (expert, proj))
                weight_scale.weight_loader(weight_scale, scale, (expert, proj))
            want_gate_up.append(torch.cat([gate[2].chunk(2)[rank], up[2].chunk(2)[rank]]))
            want_down.append(down[2].chunk(2, 1)[rank])
        got_gate_up = dequantize_block_fp8(moe.gate_up_proj, moe.gate_up_proj_scale_inv, BLOCK, BLOCK, torch.float32)
        got_down = dequantize_block_fp8(moe.down_proj, moe.down_proj_scale_inv, BLOCK, BLOCK, torch.float32)
        assert torch.equal(got_gate_up, torch.stack(want_gate_up))
        assert torch.equal(got_down, torch.stack(want_down))


def test_a_shard_that_splits_a_block_is_refused(monkeypatch):
    tp_rank(monkeypatch, 1, 2)
    w_q, scale, _ = quantized(24, 16)
    with set_fp8_config(CONFIG):
        layer = ColumnParallelLinear(16, 24)  # rank 1's 12 rows start mid-block
    with pytest.raises(ValueError, match="does not start on a 8-wide fp8 block"):
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale)


def test_a_merged_replicated_layer_may_end_on_a_partial_block(monkeypatch):
    """As DeepSeek-V3's q_a_proj (1536 rows) and kv_a_proj_with_mqa (576) share one matrix."""
    tp_rank(monkeypatch, 0, 1)
    parts = [quantized(16, 16), quantized(12, 16)]
    with set_fp8_config(CONFIG):
        layer = MergedReplicatedLinear(16, [16, 12])
    assert layer.weight_scale_inv.shape == (4, 2)
    for shard, (w_q, scale, _) in enumerate(parts):
        layer.weight.weight_loader(layer.weight, w_q, shard)
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale, shard)
    assert torch.equal(dequantized(layer), torch.cat([full for _, _, full in parts]))


def test_an_unquantized_shard_of_an_fp8_layer_is_refused(monkeypatch, tmp_path):
    """A bf16 q_proj next to fp8 k_proj and v_proj would leave q's scales unloaded."""
    tp_rank(monkeypatch, 0, 1)

    class Attn(nn.Module):
        packed_modules_mapping = {"q_proj": ("qkv_proj", "q"), "k_proj": ("qkv_proj", "k"), "v_proj": ("qkv_proj", "v")}

        def __init__(self):
            super().__init__()
            self.qkv_proj = QKVParallelLinear(16, 8, 2, 1)

    with set_fp8_config(CONFIG):
        model = Attn()
    k_q, k_scale, _ = quantized(8, 16)
    weights = {"q_proj.weight": torch.randn(16, 16), "k_proj.weight": k_q, "k_proj.weight_scale_inv": k_scale}
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="q_proj.weight is torch.float32, but lean-vLLM builds its layer in fp8"):
        load_model(model, str(tmp_path))


def test_an_input_width_with_a_partial_block_is_refused(monkeypatch):
    """Activations quantize in whole groups of block_k, so the forward pass could not run."""
    tp_rank(monkeypatch, 0, 1)
    with set_fp8_config(CONFIG), pytest.raises(ValueError, match="12 input columns"):
        ReplicatedLinear(12, 16)
    with set_fp8_config(CONFIG), pytest.raises(ValueError, match="down_proj has 12 input columns"):
        FusedMoE(num_experts=2, top_k=1, hidden_size=16, intermediate_size=12)


@pytest.mark.parametrize("capability, refused", [((8, 0), True), ((8, 9), False), ((9, 0), False)])
def test_fp8_needs_compute_capability_8_9(monkeypatch, capability, refused):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    if refused:
        with pytest.raises(ValueError, match=r"compute capability 8.9 or newer, not \(8, 0\)"):
            fp8.check_device(torch.device("cuda"))
    else:
        fp8.check_device(torch.device("cuda"))
    fp8.check_device(torch.device("cpu"))


def test_layers_built_outside_the_config_or_opting_out_stay_unquantized(monkeypatch):
    tp_rank(monkeypatch, 0, 1)
    assert ReplicatedLinear(16, 16).weight.dtype == torch.get_default_dtype()
    with set_fp8_config(CONFIG):
        assert ReplicatedLinear(16, 16, quantize=False).weight.dtype == torch.get_default_dtype()
        assert ReplicatedLinear(16, 16).weight.dtype == FP8_DTYPE
    assert fp8.get_fp8_config() is None


def test_routed_and_shared_experts_round_activations_as_the_kernel_does(monkeypatch):
    """The torch path against a per-token loop over the dequantized experts, with each multiply's input rounded."""
    tp_rank(monkeypatch, 0, 1)
    torch.manual_seed(0)
    hidden, inter, num_experts, top_k = 16, 24, 4, 2
    with set_fp8_config(CONFIG):
        moe = FusedMoE(num_experts, top_k, hidden, inter)
    gate_up, down = quantized(num_experts, 2 * inter, hidden), quantized(num_experts, hidden, inter)
    shared_gate_up, shared_down = quantized(2 * inter, hidden), quantized(hidden, inter)
    with torch.no_grad():
        moe.gate_up_proj.copy_(gate_up[0])
        moe.gate_up_proj_scale_inv.copy_(gate_up[1])
        moe.down_proj.copy_(down[0])
        moe.down_proj_scale_inv.copy_(down[1])
    x = torch.randn(5, hidden)
    topk_weights, topk_ids = torch.rand(5, num_experts).topk(top_k, dim=-1)

    def mlp(x, w_gate_up, w_down):
        h = F.linear(fake_quant_fp8(x, BLOCK), w_gate_up)
        return F.linear(fake_quant_fp8(F.silu(h[:, :inter]) * h[:, inter:], BLOCK), w_down)

    want = mlp(x, shared_gate_up[2], shared_down[2])
    for t in range(5):
        for weight, expert in zip(topk_weights[t], topk_ids[t]):
            want[t] += weight * mlp(x[t : t + 1], gate_up[2][expert], down[2][expert])[0]
    with torch.inference_mode():
        got = moe(x, topk_weights, topk_ids.int(), shared_gate_up[0], shared_down[0], shared_gate_up[1], shared_down[1])
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_the_mtp_layer_keeps_eh_proj_unquantized(monkeypatch):
    tp_rank(monkeypatch, 0, 1)
    with set_fp8_config(CONFIG):
        drafter = DeepSeekMTP(tiny_config(version=3, num_nextn_predict_layers=1))
    layer = drafter.layers[0]
    assert layer.eh_proj.weight.dtype != FP8_DTYPE
    assert layer.mtp_block.self_attn.o_proj.weight.dtype == FP8_DTYPE
    assert layer.mtp_block.mlp.gate.weight.dtype == torch.float32  # the router stays fp32


# Checkpoint weights an fp8 checkpoint quantizes: every projection but DeepSeek's router.
def is_quantized(name: str) -> bool:
    return name.endswith(("_proj.weight", "_proj_with_mqa.weight"))


@pytest.fixture(scope="module")
def process_group():
    dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    dist.destroy_process_group()


MODELS = {
    "deepseek_v3": lambda: HFDeepseekV3ForCausalLM(
        tiny_config(version=3, q_lora_rank=24, n_routed_experts=16, n_group=4, topk_group=2)
    ),
    "qwen3": lambda: HFQwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            num_hidden_layers=2,
            vocab_size=128,
            max_position_embeddings=64,
            attention_bias=False,
            initializer_range=0.1,
        )
    ),
}


def unrounded(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Activations passed through unquantized, with unit scales."""
    return x.float(), x.new_ones(*x.shape[:-1], x.size(-1) // group_size, dtype=torch.float32)


@pytest.mark.parametrize("name", list(MODELS))
def test_an_fp8_checkpoint_matches_its_dequantized_weights(name, process_group, runner, tmp_path, monkeypatch):  # noqa: F811
    """Ours on the fp8 checkpoint against transformers on the weights it dequantizes to.

    With activations left unrounded, the only difference is where the dequantization happens, so they agree to
    fp32 precision: every fp8 weight and scale reached the right place.
    """
    monkeypatch.setattr(fp8, "per_token_group_quant_fp8_torch", unrounded)
    torch.manual_seed(0)
    hf_model = MODELS[name]()
    fp8_path, dequantized_path = tmp_path / "fp8", tmp_path / "dequantized"
    for path in (fp8_path, dequantized_path):
        hf_model.save_pretrained(path)
    # transformers stacks experts in memory, so the dequantized reference goes through a checkpoint too.
    (fp8_file,), (dequantized_file,) = fp8_path.glob("*.safetensors"), dequantized_path.glob("*.safetensors")
    tensors = load_file(fp8_file)
    dequantized_tensors = dict(tensors)
    for key in [key for key in tensors if is_quantized(key)]:
        w_q, scale = quantize_block_fp8(tensors[key], BLOCK, BLOCK)
        tensors[key], tensors[f"{key}_scale_inv"] = w_q, scale
        dequantized_tensors[key] = dequantize_block_fp8(w_q, scale, BLOCK, BLOCK, torch.float32)
    save_file(tensors, fp8_file, metadata={"format": "pt"})
    save_file(dequantized_tensors, dequantized_file, metadata={"format": "pt"})
    reference = type(hf_model).from_pretrained(dequantized_path, attn_implementation="eager").eval()
    config_file = fp8_path / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization_config"] = dict(
        quant_method="fp8", activation_scheme="dynamic", weight_block_size=[BLOCK, BLOCK]
    )
    config_file.write_text(json.dumps(config))

    hf_config = AutoConfig.from_pretrained(fp8_path)
    with pytest.MonkeyPatch.context() as patch, set_fp8_config(Fp8Config.from_hf_config(hf_config)):
        patch.setenv("LEAN_VLLM_ATTENTION_BACKEND", "torch")
        model = get_model_class(hf_config)(hf_config)
    load_model(model, str(fp8_path))
    projections = [param for name, param in model.named_parameters() if name.endswith(("proj", "proj.weight"))]
    assert projections and all(param.dtype == FP8_DTYPE for param in projections)

    tokens = torch.randint(0, 128, (13,)).tolist()
    (logits,) = step(runner, model, [row(tokens, 0, len(tokens), block_table=[])])
    with torch.no_grad():
        want = reference(torch.tensor([tokens])).logits[0]
    torch.testing.assert_close(logits, want, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or fp8._IMPORT_ERROR is not None, reason="needs CUDA and Triton")
class TestTritonKernels:
    """The kernels against the torch path, at the real 128 x 128 blocks."""

    @pytest.mark.parametrize("m", [1, 33, 300])
    def test_group_quantization(self, m):
        x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
        x_q, x_s = fp8.per_token_group_quant_fp8(x, 128)
        want_q, want_s = per_token_group_quant_fp8_torch(x, 128)
        torch.testing.assert_close(x_s, want_s)
        torch.testing.assert_close(x_q.float(), want_q.float())

    @pytest.mark.parametrize("m", [1, 33, 300])
    def test_linear(self, m):
        x = torch.randn(m, 640, device="cuda", dtype=torch.bfloat16)
        w_q, scale = quantize_block_fp8(torch.randn(576, 640, device="cuda"), 128, 128)  # a partial last row block
        got = fp8_linear(x, w_q, scale, 128, 128)
        x_q, x_s = per_token_group_quant_fp8_torch(x, 128)
        x_deq = (x_q.float().unflatten(-1, (-1, 128)) * x_s.unsqueeze(-1)).flatten(-2)
        want = x_deq @ dequantize_block_fp8(w_q, scale, 128, 128, torch.float32).T
        torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("m", [1, 64, 300])
    def test_fused_moe(self, m, monkeypatch):
        from lean_vllm.layers import moe as moe_module

        e, k, hidden, inter = 8, 2, 256, 256
        gate_up = quantize_block_fp8(torch.randn(e, 2 * inter, hidden, device="cuda") * 0.05, 128, 128)
        down = quantize_block_fp8(torch.randn(e, hidden, inter, device="cuda") * 0.05, 128, 128)
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        topk_weights, topk_ids = torch.rand(m, e, device="cuda").topk(k, dim=-1)
        args = (
            x,
            gate_up[0],
            down[0],
            topk_weights,
            topk_ids.int(),
            None,
            None,
            None,
            gate_up[1],
            down[1],
            None,
            None,
            [128, 128],
        )
        got = moe_module.moe_experts(*args)
        monkeypatch.setenv("LEAN_VLLM_MOE_BACKEND", "torch")
        want = moe_module.moe_experts(*args)
        # Both round activations through fp8, so a few elements land a whole fp8 step apart: compare the mean error.
        rel = (got.float() - want.float()).abs().mean() / want.float().abs().mean()
        assert rel < 0.03, f"mean relative error {rel:.4f}"
