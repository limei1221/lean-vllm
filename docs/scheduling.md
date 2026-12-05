# Scheduling

The scheduler decides which tokens run in each step. As in vLLM V1, decode and
prefill share one token budget per step, so prompt chunks and decode tokens
run in the same batch. With async scheduling, the engine prepares the next step
while the GPU runs the current one.

Code: `engine/scheduler.py`, `engine/policy.py`, `engine/block_manager.py` and
`engine/llm_engine.py`.

## Flags

| Flag | Default | Description |
| --- | ---: | --- |
| `--max-num-batched-tokens` | 8192 | Token budget per step |
| `--max-num-seqs` | 1024 | Max sequences per step |
| `--enable-chunked-prefill` | on | Split long prompts and mix them with decode |
| `--long-prefill-token-threshold` | 0 | Max tokens per prompt per step; 0 means no limit |
| `--scheduling-policy` | `fcfs` | Or `priority` |
| `--async-scheduling` | on | Overlap CPU scheduling with GPU execution |
| `--enable-prefix-caching` | on | Reuse the KV cache of shared prompt prefixes |
| `--prefix-caching-hash-algo` | `sha256` | Or `xxhash` |
| `--kvcache-block-size` | 16 | Tokens per KV-cache block |
| `--num-kvcache-blocks` | auto, from `--gpu-memory-utilization` | Fix the KV-cache size, e.g. to compare runs |

The same options are keyword arguments of the offline `LLM(...)`.

## One step

1. **Running requests first.** Each decoding request gets one token (plus its
   drafts with [MTP](mtp-speculative-decoding.md)). Each unfinished prompt
   gets its next chunk.
2. **Then waiting requests**, in queue order, while the budget and the KV
   cache last.

Scheduling running requests first means new prompts never starve decode. Long
prompts are split across steps, so they don't stall other requests.

With `--no-enable-chunked-prefill`, the scheduler works like nano-vLLM: a step
runs either whole prompts or decodes, never both, and prompts go first.

## Preemption

When the KV cache is full, the scheduler preempts a running request: it frees
the request's blocks and puts it back in the waiting queue, to be recomputed
later. There is no swapping to CPU. Under `fcfs`, the newest request is
preempted and goes back to the front of the queue. A request that can't fit
even in an empty cache fails with a 503.

## Priority scheduling

With `--scheduling-policy priority`, the `priority` request field orders the
waiting queue: lower values first, then arrival time. The same order picks
whom to preempt: the least urgent running request goes first.

## Prefix caching

A prompt is split into blocks, and each full block is hashed together with all
blocks before it. A new request reuses the longest cached prefix and prefills
only the rest.

- A block is published to the cache once its KV is computed, so chunked
  prefills share blocks as they go.
- A prompt's last block is never reused, so there is always a token left to
  compute logits from.
- Freed blocks stay cached until evicted, least recently freed first. A
  sequence frees its last block first, so shared prefixes outlive their
  suffixes.
- `xxhash` is faster than `sha256` but not collision resistant. Use it only
  when you trust every client.

## Async scheduling

Each `step()` launches step k and finishes step k-1. The flag decides the
order:

```text
--no-async-scheduling           --async-scheduling (default)
wait for step k-1's tokens      schedule step k
process step k-1                launch step k
schedule step k                 wait for step k-1's tokens
launch step k                   process step k-1
```

With async scheduling, step k is scheduled before step k-1's tokens are known:
the scheduler assumes every running request produces one more token. The cost
is that an EOS or stop string is seen one step late, so one extra token is
computed and discarded. Requests that end at `max_tokens` don't pay this.

Three things keep it correct:

- The GPU can start step k while a separate CUDA stream copies the sampled
  tokens from step k-1 into pinned CPU memory. As soon as the copy finishes,
  the CPU can read those tokens, even if the GPU is still running step k.
- All other GPU work runs on one stream, so step k always sees step k-1's KV
  writes.
- Under tensor parallelism, every rank samples with the same seed, so no rank
  waits for rank 0 to broadcast tokens.

On an H100, async scheduling cuts offline GPU idle time from 22.5% to 3.3% and
adds 2.3–7.4% goodput under load
([17 October report](benchmark-2026-10-17-Qwen3-8B.md#offline-pipelining-removes-the-gpu-idle-and-vllm-runs-less-kernel-time)).
