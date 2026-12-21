# DeepSeek models

lean-vLLM runs DeepSeek-V2 and the DeepSeek-V3 architecture. They need three
things Qwen3 doesn't:

- **MLA** (multi-head latent attention): the KV cache stores one small latent
  per token instead of per-head keys and values.
- **MoE**: most layers route each token to a few of many experts.
- **YaRN**: RoPE scaling for long contexts.

| Model | Status |
| --- | --- |
| DeepSeek-V2-Lite, V2-Lite-Chat (16B, 2.4B active) | Served and benchmarked on one H100 |
| DeepSeek-V2 (236B) | Tested on tiny checkpoints only |
| DeepSeek-V3 architecture | Tested on tiny checkpoints only, including [FP8](fp8-weights.md) ones |

Outputs match transformers on tiny random checkpoints. Real-weight outputs
have not yet been compared against vLLM.

## Quick start

V2-Lite's bf16 weights are 31 GB, so you need a GPU with at least 40 GB.

```bash
uv sync --extra cuda --extra flashmla
uv run hf download deepseek-ai/DeepSeek-V2-Lite-Chat --local-dir ~/workspace/huggingface/DeepSeek-V2-Lite-Chat
uv run lean-vllm serve ~/workspace/huggingface/DeepSeek-V2-Lite-Chat
```

The `flashmla` extra builds FlashMLA from source (Linux x86_64, `nvcc` 12.9+).
It pins the commit vLLM builds; don't use upstream `main`, which dropped
Hopper. Without it, MLA layers run on `flash_attn_3`, which has no full decode
graphs.

On CUDA 13, the build looks for the CCCL headers in
`/usr/local/cuda/include/cccl`. `pyproject.toml` adds that folder to the host
compiler's include path. If your toolkit is somewhere else and the build fails
with `cuda/std/utility: No such file or directory`, edit the `CPLUS_INCLUDE_PATH`
entry under `[tool.uv.extra-build-variables]` to point at your toolkit's
`include/cccl`.

`--tensor-parallel-size N` shards attention heads and expert weights. Add
`--enable-expert-parallel` to place whole experts on each GPU instead. Both
are tested on CPU only. Pipeline parallelism and data parallelism are not
supported; the only quantization is [block FP8](fp8-weights.md).

On one H100, median TPOT with no queueing is 4.7 ms against vLLM 0.26.0's
4.3 ms. Under load, goodput is within 1.1% of vLLM's up to load 48, and peaks
at 32.0 requests/s against vLLM's 31.1
([17 October report](benchmark-2026-10-17-DeepSeek-V2-Lite.md)).

## MLA

Each token caches a 512-dim compressed KV plus a 64-dim RoPE key per layer: 576
values, against 16 heads × (192 + 128) = 5,120 for a standard KV cache in
V2-Lite. `MLAAttention` (`layers/attention.py`) owns this layout.

- **Prefill** expands the latents into per-head keys and values with
  `kv_b_proj` and runs standard attention. Cached context is expanded in chunks
  and merged by log-sum-exp, as in vLLM, to bound memory.
- **Decode** skips the expansion. Since `qᵀ(W_UK c) = (W_UKᵀ q)ᵀ c`, each query is
  projected into latent space and attends the cached latents directly, as one
  shared key head; `W_UV` is applied after attention. `flashmla` and `torch`
  implement this as `mla_decode`.
- **Mixed batches** are split: decode rows use `mla_decode`, the rest expand.

## MoE

`FusedMoE` (`layers/moe.py`) stacks the routed experts into two weight tensors
and runs them as grouped GEMMs: a Triton kernel on CUDA (`layers/fused_moe.py`,
after vLLM's fused MoE) and `F.grouped_mm` elsewhere. Set
`LEAN_VLLM_MOE_BACKEND=triton|torch` to force one.

- Routing follows vLLM's `grouped_topk`: softmax with greedy or group-limited
  selection for V2, sigmoid with a correction bias (`noaux_tc`) for V3.
- Shared experts run in the same op, on a side CUDA stream for steps of up to
  256 tokens. Their output is added before the tensor-parallel all-reduce, so
  each layer reduces once.
- Routing, block alignment and SiLU-and-mul are fused into a few Triton
  launches, and nothing syncs with the host, so the MoE fits inside CUDA
  graphs.

### Tuning the MoE kernel

As in vLLM, the Triton tile sizes are tuned offline for each batch size:

```bash
uv run python benchmarks/tune_moe.py --model ~/workspace/huggingface/DeepSeek-V2-Lite-Chat --tune
```

This writes `E={experts},N={intermediate size},device_name={GPU}.json`, with
`,dtype=fp8_w8a8,block_shape=[128,128]` before `.json` for an
[FP8 checkpoint](fp8-weights.md). Pass
`--tp-size` and `--enable-expert-parallel` to tune the shape one rank holds.
At runtime the layer looks in `$LEAN_VLLM_TUNED_CONFIG_FOLDER`, then in
`lean_vllm/layers/moe_configs/`, and otherwise uses vLLM's defaults with a
warning. Files from vLLM's tuner work unchanged. No tuned file ships yet for
V2-Lite on an H100, and vLLM ships none either.

### Expert parallelism

`--enable-expert-parallel` follows vLLM without data parallelism: the
expert-parallel group is the tensor-parallel group. Attention, dense layers and
shared experts stay tensor-parallel. Each rank holds a contiguous range of
whole experts instead of a slice of every expert.

Every rank still routes every token. Experts a rank doesn't hold contribute
zero, and the existing all-reduce sums the results. Communication is
unchanged; each rank runs full-width GEMMs for 1/N of the experts instead of
1/N-width GEMMs for all of them.

## YaRN

`layers/rotary_embedding.py` computes YaRN's frequencies and scaling. The
softmax scale is multiplied by `mscale²` (about 1.59 for V2-Lite). DeepSeek
rotates adjacent pairs (GPT-J style), not halves.

## CUDA graphs

FlashMLA builds its decode schedule on the GPU, so a full graph captures the
whole decode step, attention included. On other backends, decode falls back to
piecewise graphs. The MoE op runs inside a piece: it sizes its launch from the
batch shape rather than the routing, so it never reads a count back to the
host.
