# FP8 weights

lean-vLLM loads block-quantized FP8 checkpoints, the format of DeepSeek-V3 and
Qwen3's `-FP8` releases, and keeps their weights in FP8 on the GPU. No flag is
needed: the checkpoint's `quantization_config` turns it on.

```bash
uv run hf download Qwen/Qwen3-8B-FP8 --local-dir ~/workspace/huggingface/Qwen3-8B-FP8
uv run lean-vllm serve ~/workspace/huggingface/Qwen3-8B-FP8
```

**Status:** tested on CPU with tiny checkpoints only. The Triton kernels have
not yet run on a GPU, and no real FP8 checkpoint has been served or compared
against vLLM.

## The format

Each projection weight is `float8_e4m3fn` with one fp32 scale per 128 × 128
tile, stored beside it as `weight_scale_inv`. Despite the name, the scale
multiplies: `w = w_q * scale`. Embeddings, `lm_head`, norms and MTP's
`eh_proj` stay in the model dtype, and DeepSeek's router in fp32.

lean-vLLM supports only this layout (`quant_method: fp8`, `weight_block_size`,
dynamic activations). Per-tensor FP8, static activation scales and other
quantization methods are refused when the config loads.

## Computation (W8A8)

As in vLLM's Triton path (`layers/fp8.py`):

1. Each input row is quantized to FP8 in groups of 128, one scale per group.
2. A block-scaled GEMM multiplies FP8 by FP8. Each K tile's product is scaled
   by the input's group scale and the weight's tile scale, then added to an
   fp32 accumulator.

The fused MoE kernel does the same per expert, quantizing its input before
each of its two GEMMs. The MLA decode path multiplies by `kv_b_proj` in latent
space, so it keeps a copy of that weight in the model dtype, dequantized once
after loading, as vLLM does.

Off CUDA, the same rounding runs in torch: inputs are rounded through FP8 and
weights are dequantized. Linear layers then multiply in fp32; the MoE
dequantizes its experts to the model dtype and multiplies in that. This is what
the CPU tests check and what the Triton kernels are compared against.

## Tensor parallelism

A rank must hold whole 128-row (or 128-column) tiles, so its scales are a
slice of the checkpoint's. Loading raises if a shard would start inside a
tile. Merged projections may end on a partial tile, as V3's `q_a_proj` (1,536
rows) and `kv_a_proj_with_mqa` (576) do when fused.

## Tuning

`benchmarks/tune_moe.py --model <fp8 checkpoint> --tune` tunes the MoE kernel
with FP8 weights. It writes the file name vLLM uses
(`...,dtype=fp8_w8a8,block_shape=[128,128].json`), so vLLM's tuned files are
found too. A K tile must not span two scale blocks, so wider tiles in those
files are capped at 128, as vLLM caps them. The dense GEMM uses vLLM's default
tile sizes; per-shape tuning is not implemented yet.
