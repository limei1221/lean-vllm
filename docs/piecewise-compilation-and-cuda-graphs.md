# Piecewise compilation and CUDA graphs

In eager PyTorch, a forward step pays two costs:

- **Launch overhead**: hundreds of small kernels, each launched from Python.
  This dominates small steps, where the GPU waits for the CPU.
- **Memory traffic**: every unfused elementwise op reads and writes the whole
  activation. This grows with the number of tokens.

As in vLLM, Inductor (`torch.compile`) fuses elementwise ops to cut memory
traffic, and CUDA graphs replay a whole sequence of launches with one call.
Pure decode steps run as one full CUDA graph. Prefill and mixed steps can't,
because attention's shape changes every step, so the model is split at
attention: the code between attention ops is compiled and captured, and
attention runs eagerly.

## Modes

Set with `--cudagraph-mode`:

| Mode | Pure decode | Prefill and mixed |
| --- | --- | --- |
| `full_and_piecewise` (default) | Full graph | Piecewise graphs |
| `full` | Full graph | Compiled, no graph |
| `piecewise` | Piecewise graphs | Piecewise graphs |
| `none` | Eager | Eager |

`--enforce-eager` and CPU runs use `none`. If an attention backend can't run
decode inside a full graph, `full_and_piecewise` falls back to `piecewise`.

Graphs cover steps of up to 512 tokens. Larger steps are GPU-bound, so they run
the compiled code without a graph: padding to a bucket would cost more than the
saved launches.

## Why decode fits in one graph and prefill doesn't

A CUDA graph replays recorded kernels exactly, so captured code needs fixed
shapes, fixed memory addresses and no host logic (`.item()`, `.tolist()`, or
Python branches on tensor values).

- **Pure decode** meets these rules. Every row has one query (or 1 + k with MTP
  drafts), so the batch size fixes every shape. Padding rows have context
  length 0 and write nothing to the cache.
- **Prefill and mixed** steps don't. Attention's sequence lengths change every
  step and are planned on the host. The rest of the model processes each
  token independently, so padding is harmless there.

## Piecewise execution

The model is traced once and cut at every attention op:

```text
input_ids, positions
  -> piece 0       embedding, layer 0 up to attention      compiled, captured
  -> attention 0   eager, real tokens only
  -> piece 1       rest of layer 0, layer 1 up to attention compiled, captured
  ...
  -> piece L       rest of the last layer, final norm      compiled, captured
```

An L-layer model has L + 1 pieces. Each piece is compiled once for a symbolic
token count and captured once per bucket size. A step is padded up to the
nearest bucket, and attention slices off the padding, so padding rows never
touch the KV cache.

Bucket sizes match vLLM's: 1, 2, 4, every 8 up to 248, then every 16 from 256,
up to `min(2 × max_num_seqs, 512, max_num_batched_tokens)`. The defaults give
51 sizes; for example, a 300-token step pads to 304.

## Implementation

| File | Role |
| --- | --- |
| `engine/compilation.py` | Split the traced graph at attention, compile each piece, capture and replay it per bucket |
| `engine/cuda_graphs.py` | Pick a bucket, pad inputs into fixed buffers, capture and replay full graphs |
| `engine/model_runner.py` | Startup order, capture sizes, choose how each step runs (`_step_kind`) |
| `layers/attention.py` | Attention custom ops, which mark the split points and drop padding rows |

- **Trace once.** The model is compiled with `fullgraph=True`, the token
  dimension marked dynamic and all guards skipped, so every token count
  reuses the same compiled code without recompiling.
- **Split at custom ops.** Attention is called through the custom ops
  `lean_vllm::attention` and `lean_vllm::mla_attention`, which Dynamo keeps as
  single nodes. `split_at_attention` cuts the graph there. The MoE op
  `lean_vllm::moe_experts` is also opaque, but stays inside a piece.
- **Fixed addresses.** Inputs are copied into preallocated buffers. Attention
  writes into an output tensor allocated by the previous piece, so its address
  is the same on every replay.
- **One memory pool.** All graphs share one pool and are captured largest
  first, so smaller graphs reuse the same memory.
- **Startup order.** Warmup compiles the model, the KV cache is sized from the
  memory left, and then graphs are captured. Graph memory comes on top of the
  KV cache.

## Notes

- The first start compiles the model. Inductor caches the result on disk.
- Greedy output can differ slightly from eager mode, because padding and fusion
  change which kernels run.
- Model code must trace as one graph, and must not sync with the host inside a
  piece. `tests/test_compilation.py` checks both for Qwen3 and DeepSeek.
- `/metrics` labels each step `graph`, `piecewise`, `prefill` or `decode`
  (compiled, no graph fits), or `enforced` (eager).
