# Disaggregated prefill/decode

Prefill and decode run on separate engines. A prefill instance computes each
prompt's KV cache, a decode instance reads it GPU to GPU over RDMA and
generates the rest, and a proxy splits each request between them. Long prompts
then no longer stall other requests' decode, and each side can use its own
batch and tensor-parallel sizes.

The design follows vLLM V1's `NixlConnector`: the same `--kv-transfer-config`
and `kv_transfer_params`, a connector with a scheduler half and a worker half,
and a proxy modeled on vLLM's `toy_proxy_server.py`.

**Status:** tested on CPU against a fake NIXL agent only. It has not run on
GPUs or been benchmarked.

## Quick start

Install the `nixl` extra (Linux only). This example runs prefill on two GPUs,
decode on one, and the proxy, all on one host:

```bash
uv sync --extra cuda --extra nixl
MODEL=~/workspace/huggingface/Qwen3-8B
CUDA_VISIBLE_DEVICES=0,1 uv run lean-vllm serve $MODEL --port 8100 \
    --tensor-parallel-size 2 --kv-transfer-config '{"kv_role": "kv_producer", "kv_port": 14579}'
CUDA_VISIBLE_DEVICES=2 uv run lean-vllm serve $MODEL --port 8200 \
    --kv-transfer-config '{"kv_role": "kv_consumer"}'
uv run lean-vllm proxy --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 --port 8000
```

Clients send requests to the proxy on port 8000, as to a single server.
`--prefill` and `--decode` accept several URLs, used round-robin. Across hosts,
set `kv_ip` on each prefill server to an address the decode servers can reach.

`--kv-transfer-config` takes JSON, as in vLLM. Every key is optional:

| Key | Default | Description |
| --- | --- | --- |
| `kv_connector` | `NixlConnector` | The only connector |
| `kv_role` | `kv_both` | `kv_producer` (prefill), `kv_consumer` (decode), or `kv_both` |
| `kv_ip` | `127.0.0.1` | Address where a prefill instance answers handshakes |
| `kv_port` | 14579 | Rank r answers on `kv_port + r` |
| `engine_id` | random | Instance id; decode rejects blocks from a restarted prefill instance |

`LEAN_VLLM_NIXL_ABORT_REQUEST_TIMEOUT` (default 480 s, as vLLM's) is how long a
prefill instance keeps blocks no one has read before freeing them.

## Features

- All models: Qwen3's keys and values, and DeepSeek's MLA latents.
- Different tensor-parallel sizes on each side. Each size only has to divide
  the number of KV heads.
- Prefix caching on both sides. Decode reads only the blocks it doesn't
  already have.
- If a transfer fails for any reason, the decode instance prefills the prompt
  itself.

Not supported: streaming KV layer by layer during prefill, and
[MTP](mtp-speculative-decoding.md).

## Request flow

1. The proxy sends the request to a prefill server with `"max_tokens": 1` and
   `"kv_transfer_params": {"do_remote_decode": true}`.
2. The prefill server computes the prompt, holds its KV blocks, and replies
   with `kv_transfer_params` saying where they are.
3. The proxy sends the original request, with those `kv_transfer_params`, to a
   decode server.
4. The decode server allocates blocks and reads the KV from the prefill ranks.
   Each read notifies the prefill instance, which frees its blocks. As in
   vLLM, decode then recomputes the last prompt token and samples the first
   output token itself.

You can follow these steps without the proxy. A server started without
`--kv-transfer-config` rejects `kv_transfer_params` with a 400.

## Design

As in vLLM's `KVConnectorBase_V1`, the connector has two halves:

- **Scheduler half** (`KVConnectorScheduler`, called from `Scheduler`). On
  decode, it finds which prompt tokens to load beyond local prefix-cache hits
  and parks the request in `WAITING_FOR_REMOTE_KVS` until the load finishes.
  On prefill, it holds a finished request's blocks until they are read.
- **Worker half** (`KVConnectorWorker`, one per GPU rank, in `ModelRunner`).
  It registers the rank's KV cache with NIXL, handshakes with each prefill
  rank it reads from, and posts the RDMA reads.

The KV cache uses the HND layout, `(block, head, token, dim)`, so each head's
slice of a block is contiguous. A decode rank reads only its own heads, from
each prefill rank that holds some of them, directly into place. MLA latents
are the same on every rank, so a decode rank reads whole blocks from one
prefill rank.

Under async scheduling, a step still in flight may write to newly allocated
blocks. Reads into them are posted only after that step finishes.

Unlike vLLM's connector, the two tensor-parallel sizes need not divide each
other. It has no heartbeats, push mode or host-buffer staging.

## Failure handling

| Event | Result |
| --- | --- |
| Prefill instance unreachable, restarted or incompatible | Decode prefills the prompt itself |
| A read fails | Decode prefills the prompt itself; prefill frees its blocks now or at the timeout |
| No decode instance reads the blocks | Prefill frees them at the timeout |
| Client aborts during the transfer | The request ends; its blocks are freed once the reads finish |
| Prefill request aborted | The proxy forwards the request as is, and decode prefills it |

## Metrics

| Metric | Instance | Counts |
| --- | --- | --- |
| `lean_vllm:kv_transfers_total` | Decode | Finished loads |
| `lean_vllm:kv_transfer_failures_total` | Decode | Failed loads |
| `lean_vllm:kv_transfer_time_seconds` | Decode | Time per load |
| `lean_vllm:kv_transfer_bytes` | Decode | Bytes per load |
| `lean_vllm:kv_transfer_expired_total` | Prefill | Requests whose blocks were freed unread at the timeout |

Throughput is `kv_transfer_bytes_sum / kv_transfer_time_seconds_sum`.

## Next steps

Run on RDMA hardware and compare against a single instance: TTFT and TPOT
under prefill-heavy load, at equal and different tensor-parallel sizes.
