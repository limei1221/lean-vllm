# Online serving

`lean-vllm serve` runs a model behind an OpenAI-compatible HTTP API, with
streaming, cancellation and Prometheus metrics. One server serves one model
(Qwen3 or [DeepSeek](deepseek-v2.md)).

## Quick start

```bash
uv sync --extra serve
uv run lean-vllm serve ~/workspace/huggingface/Qwen3-8B --port 8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
completion = client.chat.completions.create(
    model="Qwen3-8B",
    messages=[{"role": "user", "content": "introduce yourself"}],
    max_tokens=256,
)
print(completion.choices[0].message.content)
```

The model id is the model folder name unless you set `--served-model-name`.
[`example_serving.py`](../example_serving.py) streams two prompts concurrently.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/completions` | Prompt as a string or token ids |
| `POST /v1/chat/completions` | Messages, formatted with the chat template |
| `GET /v1/models` | The served model |
| `GET /health` | 200, or 503 once the engine has died |
| `GET /metrics` | Prometheus metrics |

Set `"stream": true` to stream over Server-Sent Events. No API key is checked.

Supported request parameters: `max_tokens` (default 64), `temperature`,
`top_p`, `top_k`, `stop`, `stream` and `stream_options.include_usage`. Extra
parameters, as in vLLM:

- `ignore_eos`: always generate `max_tokens` tokens.
- `priority`: lower runs first, with `--scheduling-policy priority`.
- `kv_transfer_params`: used by [disaggregated prefill](disaggregated-prefill.md).

Other parameters, such as `n > 1`, `logprobs`, `seed`, penalties or `tools`,
return a 400 rather than being silently ignored. No-op values such as
`"min_p": 0` are accepted.

| Status | Cause |
| ---: | --- |
| 400 | Unsupported parameter, or prompt + `max_tokens` exceeds the context length |
| 404 | Unknown `model` |
| 503 | The engine died, or the request can never fit in the KV cache |

Once a stream has started, errors arrive as SSE error events. When a client
disconnects, its request is aborted and its KV blocks are freed.

## Common flags

Every `Config` field is a flag; `lean-vllm serve --help` lists them all.

| Flag | Default | Description |
| --- | ---: | --- |
| `--max-model-len` | 4096 | Context length, capped at the model's |
| `--gpu-memory-utilization` | 0.9 | GPU memory for weights, activations and KV cache |
| `--tensor-parallel-size` | 1 | Number of GPUs, up to 8 |
| `--enable-expert-parallel` | off | MoE only; see [expert parallelism](deepseek-v2.md#expert-parallelism) |
| `--cudagraph-mode` | `full_and_piecewise` | See [CUDA graphs](piecewise-compilation-and-cuda-graphs.md) |
| `--enforce-eager` | off | Disable compilation and CUDA graphs |
| `--speculative-config` | none | See [MTP](mtp-speculative-decoding.md) |
| `--kv-transfer-config` | none | See [disaggregated prefill](disaggregated-prefill.md) |

Batching, prefix caching and priority flags are in [scheduling.md](scheduling.md).

## Architecture

```text
API server process                   Engine core process
------------------                   -------------------
FastAPI: tokenize, SSE               EngineCore loop
AsyncLLM: streams, detokenize          Scheduler
AsyncMPClient   ----- ZMQ ----->       ModelRunner
                <---- ZMQ ------
```

As in vLLM, the engine runs in its own process (`engine/core.py`). The API
server tokenizes, detokenizes and streams; the engine schedules and runs
steps and returns token ids. The two processes don't share a Python GIL, so
streaming never slows down the engine loop.

New requests and aborts reach the engine between steps. If the engine
crashes, all pending requests fail, `/health` returns 503, and the server
exits so a supervisor can restart it.

There is no admission control: as in vLLM, the waiting queue is unbounded, so
overload shows up as higher latency, not rejected requests.

## Metrics

`/metrics` uses vLLM's metric names under the `lean_vllm:` prefix:

- per step: count, time, tokens, prefill/decode split, and how it ran (CUDA
  graph, piecewise graphs, or no graph);
- preemptions, prefix-cache hits and KV-cache usage;
- histograms of TTFT, TPOT, queue time and end-to-end latency;
- speculative decoding and KV transfer counters, when enabled.

Prefix-cache counters count blocks, where vLLM's count tokens. For GPU
utilization, divide `model_busy_seconds_total` by wall-clock time;
`nvidia-smi` reads higher because it counts any running kernel as busy.

## Benchmarks

```bash
uv run python benchmarks/bench_serving.py --dataset lognormal --request-rate 8
uv run python benchmarks/sweep.py --model ~/workspace/huggingface/Qwen3-8B \
    --suite rate --rates 1,2,4,8,16 --kvcache-tokens 327680 --out results/8b
```

`bench_serving.py` uses the OpenAI SDK, so it runs against vLLM unchanged.
`sweep.py` starts a fresh server for each configuration. Only
`--dataset prefix` sends shared prefixes. See the
[runbook](benchmark-runbook.md) for a full run.

On Qwen3-8B on one H100, lean-vLLM matches vLLM 0.26.0 below saturation and
is 0.6–1.7% behind at peak throughput
([17 October report](benchmark-2026-10-17-Qwen3-8B.md)).
