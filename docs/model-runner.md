# Model runner

`ModelRunner` runs the model on one GPU, one process per tensor-parallel rank.
Its step loop follows vLLM's
[Model Runner V2](https://docs.vllm.ai/en/stable/design/model_runner_v2/): each
request's state stays on the GPU, and every step is queued without waiting for
the one before.

**Status:** tested on CPU, on tiny checkpoints and Qwen3-0.6B. Its two Triton
kernels compile for an H100 but have not run on a GPU, and the
[recorded benchmarks](benchmark-results-2026-10-17.md) predate this step loop.
To test the kernels on a GPU, run
`uv run pytest tests/test_input_batch.py tests/test_sampler.py`.

## One step

1. **Send changes.** `StepInputBuilder` compares the scheduler's output with
   what the ranks already hold. A new request is sent in full, then only its new
   blocks and token counts. A preempted request counts as finished, and rejoins
   later as a new one.
2. **Update state.** `RequestState` gives each request one fixed row until it
   leaves. A `StagedWriteTensor` packs all of a step's writes, such as new
   blocks, into one copy and applies them with one kernel.
3. **Build inputs.** The host plans the layout. A kernel then gathers tokens,
   drafts, positions and cache slots from the state rows.
4. **Run and sample.** The Gumbel-max kernel reads temperatures and seeds
   through a row index, so they are never copied per logits row, and it never
   stores the noise or a softmax.
5. **Advance.** The GPU writes the sampled tokens, drafts and token counts back
   to the state rows, where the next step finds them.

Each host-to-GPU copy has its own temporary pinned memory, so no step waits to
reuse a buffer. The runner waits for the GPU in one case: speculative decoding
when MLA latents must be expanded, which needs exact lengths on the host.

## Sampling

Noise depends only on the request's seed and the token's position. A request
therefore samples the same tokens whatever shares its batch, after a
preemption, and with or without drafts, up to floating-point differences in the
logits. Every rank draws the same tokens with no shared generator state.

This also simplifies [draft verification](mtp-speculative-decoding.md#verification):
sample every position, then keep the drafts that match.

Both kernels have a PyTorch version for CPU. The two random generators differ,
so a CPU and a GPU sample different tokens.

## Implementation

| File | Role |
| --- | --- |
| `engine/step_input.py` | What the engine sends the ranks, and `StepInputBuilder` |
| `engine/request_state.py` | `RequestState`: rows and everything stored in them |
| `engine/buffers.py` | Non-blocking copies, `HostTensor`, `StagedWriteTensor` |
| `engine/input_batch.py` | Batch layout and the input kernel |
| `layers/sampler.py` | Top-k and top-p, and the Gumbel-max kernel |
| `engine/model_runner.py` | `ModelRunner`: startup, the step loop, and [CUDA graphs](piecewise-compilation-and-cuda-graphs.md) |

## Differences from vLLM

- Prompt tokens stay in host memory and each chunk is copied with the step's
  other inputs. vLLM's kernels read them over unified addressing.
- Rows start at twice `--max-num-seqs` and double when they run out, because
  the scheduler caps the sequences in a step, not the running ones.
- Draft steps replay one graph each. vLLM can fuse them into one.
