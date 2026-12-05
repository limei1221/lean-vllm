# Attention backends

Models describe *what* attention to compute; a backend decides *how*. Model
code never imports a kernel, so the same model runs on a laptop with plain
PyTorch and on an H100 with FlashAttention-3. As in vLLM, each layer picks its
backend when it is built.

## Backends

| Backend | Hardware | Layers | CUDA graphs |
| --- | --- | --- | --- |
| `torch` | CPU or any GPU | All; fp32, fp16, bf16 | None (eager) |
| `flashinfer` | sm80+ (A100, H100), Linux | Standard attention; fp16, bf16; head size 64, 128 or 256 | Full + piecewise |
| `flash_attn_3` | H100/H200, Linux x86_64 | Standard and MLA; fp16, bf16; head size up to 256, a multiple of 8 | Full + piecewise |
| `flashmla` | H100/H200, Linux x86_64 | MLA only, with 512 + 64 latent dims; prefill runs on FA3 | Full + piecewise |

`torch` is the reference: simple and correct, not fast. Use it for development
and tests, not benchmarks. FlashAttention-2 is not supported, so MLA layers on
an A100 fall back to `torch`. MLA layers on `flash_attn_3` get piecewise
graphs only, because its decode expands latents rather than reading them
directly.

## Selection

Each layer describes itself as a `LayerSpec` (head size, head counts, dtype,
and kind: `decoder` or `mla`) and takes:

1. the backend named by `LEAN_VLLM_ATTENTION_BACKEND`, if set;
2. otherwise the first available backend among `flashmla`, `flash_attn_3`,
   `flashinfer` and `torch` whose `validate_configuration(spec)` accepts it.

```bash
LEAN_VLLM_ATTENTION_BACKEND=torch uv run python example.py
```

So an fp32 layer gets `torch` even on an H100, and layers of one model may use
different backends. If the forced backend can't serve a layer, startup fails
with the reason rather than silently falling back to a slower backend. When
MLA layers get `flashmla`, the KV-cache block size switches to 64 tokens, the
only size FlashMLA reads.

## Installing the kernels

- **FlashAttention-3, FlashInfer and Triton**: `uv sync --extra cuda` (Linux).
  FA3 has no official wheel, so `pyproject.toml` pins a third-party x86_64
  build. FlashInfer compiles its kernels on first use and needs `nvcc`.
- **FlashMLA**: `uv sync --extra cuda --extra flashmla` (Linux x86_64, needs
  `nvcc`). It builds from source; see [DeepSeek](deepseek-v2.md#quick-start).

## Interface

`AttentionBackend` in `attention/abstract.py`:

| Method | Description |
| --- | --- |
| `store_kvcache` | Write this step's keys and values into the paged cache |
| `prefill` | Attention over packed variable-length rows, reading cached keys when a row resumes |
| `decode` | One query per row against the paged cache; the path full CUDA graphs capture |
| `forward` | One step: `decode`, `prefill`, or both if the backend splits the batch |
| `validate_configuration` | Why the backend can't serve a `LayerSpec`; empty if it can |
| `get_kv_cache_shape` | The cache layout, which each backend owns |
| `varlen_with_lse`, `mla_decode`, `store_latents` | MLA support |

Inputs are packed, not padded: `prefill` takes `q` as
`[num_tokens, num_heads, head_dim]` and `decode` as
`[batch_size, num_heads, head_dim]`. Capability flags such as
`supports_full_cudagraph()` and `split_decodes()` tell the runner which graph
modes it can use.

## Design notes

**Bottom-right causal mask.** With chunked prefill or prefix caching, a row has
fewer queries than keys, and its queries are the last ones. PyTorch SDPA's
`is_causal=True` aligns the mask top-left and silently gives wrong results
then, so `torch` builds the mask from positions. FlashAttention aligns
bottom-right.

**Mixed batches.** A decode row is a prefill row with one query, so FA3 runs a
mixed step in one call. `torch`, `flashinfer` and MLA layers split it instead,
as vLLM's FlashInfer and MLA backends do: the runner puts one-query rows
first, and `forward` sends them to `decode` and the rest to `prefill`.

**Plan once per step.** FA3's tile schedule and FlashInfer's `plan()` are built
on the step's first layer and reused by the others. Before a full graph
replays, `before_full_graph_replay` refreshes them in fixed buffers.

**KV-cache layout.** By default the cache is NHD, `(block, token, head, dim)`.
Disaggregated prefill uses HND, `(block, head, token, dim)`, so each head's
slice of a block is contiguous for NIXL reads. Set
`LEAN_VLLM_KV_CACHE_LAYOUT=HND` to use it elsewhere.

## Status

`tests/test_attention_backends.py` checks every backend available on the
machine against a dense reference. FA3 and FlashMLA have served benchmarks on
an H100. **`flashinfer` has never run on a GPU**: it targets the
`flashinfer-python` 0.7.0 API and is tested only on CPU, with fake wrappers.
