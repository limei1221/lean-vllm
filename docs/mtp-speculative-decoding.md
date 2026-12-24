# MTP speculative decoding

DeepSeek-V3 checkpoints include a **multi-token prediction (MTP)** layer,
trained to predict the token after next. lean-vLLM uses it as a draft model:
it drafts k tokens, the target model verifies them in one forward pass, and
each accepted draft saves one decode step.

## Usage

```bash
uv run lean-vllm serve <deepseek-v3-style checkpoint> \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
```

The config uses vLLM's format. In lean-vLLM, `deepseek_mtp` is an alias for
`mtp`. Both use the checkpoint's own MTP layers to draft tokens. If you omit
`method`, it defaults to `mtp`. The checkpoint must contain MTP layers.
DeepSeek-V2 and Qwen3 have none.

**Status:** tested on CPU with tiny random checkpoints only. It has not run on
a GPU, and no real V3 model has run. [FP8 weights](fp8-weights.md), the
format V3 ships in, are supported but tested on tiny checkpoints only.

**Limitations:**

- Drafts are always greedy.
- Only the checkpoint's own MTP layers can draft: no EAGLE, n-gram or separate
  draft model.
- Can't be combined with disaggregated prefill.

## How it works

At small batch sizes, decoding is memory-bound: scoring `[x, d1, ..., dk]`
costs about the same as scoring `[x]`, but yields k + 1 next-token
distributions. The target keeps the longest prefix of drafts it agrees with,
plus one token of its own, so each step emits 1 to k + 1 tokens.

### The MTP layer

```text
target hidden state h[i]     embedding of token t[i+1]
          hnorm                        enorm
            └───────── concat ──────────┘
                    eh_proj (2H → H)
               one decoder layer (MLA + MoE)
                    shared_head.norm
          target's lm_head  →  logits for t[i+2]
```

The layer shares the target's embedding and `lm_head`. Its own KV cache lives
in the same blocks as the target's. To draft k tokens, the layer is chained:
its output hidden state and its own draft feed the next pass.

### Verification

Greedy drafts make rejection sampling simple: sample every position from the
target, then keep the drafts up to the first that differs. With `p` the target's
distribution after temperature, top-k and top-p, this:

- accepts draft `d` with probability `p(d)`;
- on rejection, has already sampled from `p` with `d` removed;
- if every draft is accepted, adds one bonus token.

The output follows the target's distribution exactly. Sampling noise depends only
on the [seed and position](model-runner.md#sampling), so a request gets the same
tokens with and without drafting, up to floating-point differences.

### Example (k = 2)

A request last committed `x` at position `p` and holds drafts `d1, d2`.

1. The target runs `[x, d1, d2]`. Say it accepts `d1` and rejects `d2`,
   sampling `r` instead. The request emits `[d1, r]`.
2. The MTP layer pairs the target's hidden states with the next tokens,
   `(h[p], d1)` and `(h[p+1], r)`, and drafts `e1` from position `p+1`. A
   second pass drafts `e2`.
3. The next step verifies `[r, e1, e2]`.

## Implementation

| File | Role |
| --- | --- |
| `models/deepseek_mtp.py` | `DeepSeekMTP`: the MTP layers and their weight loading |
| `spec_decode/rejection_sampler.py` | Verifies all drafts of a batch on the GPU |
| `spec_decode/mtp_proposer.py` | Runs the drafter after each target step |
| `engine/input_batch.py` | Builds verify batches |
| `engine/request_state.py` | Keeps drafts on the GPU between steps |
| `engine/scheduler.py` | Schedules 1 + k tokens per decoding request, reserves and releases cache slots |

- **No host sync.** Verification, drafting and the next step's inputs stay on
  the GPU. With async scheduling, the scheduler assumes every draft is
  accepted; the runner corrects the next step's positions on the GPU, as vLLM
  does. Rejected slots are released when the tokens reach the host.
- **Drafter KV.** The first draft pass runs over every token the target ran,
  prompt chunks included, so the drafter's KV cache stays complete.
- **CUDA graphs.** When every request verifies 1 + k tokens, the target replays
  full decode graphs captured with 1 + k queries per row. The drafter's first
  pass uses piecewise graphs; later passes use full graphs.
- **Prefix caching.** The drafter's KV at a block's last position depends on
  the next block's first token, so the last cached block is recomputed, as
  vLLM does for EAGLE and MTP.
- **Tensor parallelism.** Logits are all-gathered, so every rank drafts the
  same tokens.

## Metrics

`/metrics` exports vLLM's speculative decoding counters under `lean_vllm:`:
`spec_decode_num_drafts_total`, `spec_decode_num_draft_tokens_total`,
`spec_decode_num_accepted_tokens_total` and
`spec_decode_num_accepted_tokens_per_pos_total`. The acceptance rate is
accepted tokens divided by draft tokens.
