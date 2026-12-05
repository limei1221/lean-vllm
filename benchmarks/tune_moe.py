"""Tune the Triton MoE's launch config per batch size, as vLLM's benchmarks/kernels/benchmark_moe.py --tune does.

Every config in the search space is timed on random routing for each batch size, and the fastest is written to
E=..,N=..,device_name=...json, the file lean_vllm/layers/fused_moe.py looks up at runtime. Without --tune, it
times the config the runtime would pick. This script benchmarks each batch size in turn on one GPU, while vLLM
uses Ray to benchmark different batch sizes in parallel across available GPUs.
An fp8 checkpoint is tuned with fp8 weights and written to the file name vLLM gives it (dtype=fp8_w8a8,block_shape=...).

    uv run python benchmarks/tune_moe.py --model ~/workspace/huggingface/DeepSeek-V2-Lite-Chat --tune
"""

import argparse
import gc
import json
import os
from datetime import datetime
from itertools import product

import torch
import triton
from tqdm import tqdm
from transformers import AutoConfig

from lean_vllm.layers.fp8 import Fp8Config, quantize_block_fp8
from lean_vllm.layers.fused_moe import (
    CONFIG_DIR,
    fused_experts,
    get_config_file_name,
    silu_and_mul,
    try_get_optimal_moe_config,
)

BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096]
# vLLM's CUDA search space: 1,920 configs.
SEARCH_SPACE = dict(
    BLOCK_SIZE_M=[16, 32, 64, 128, 256],
    BLOCK_SIZE_N=[32, 64, 128, 256],
    BLOCK_SIZE_K=[64, 128, 256],
    GROUP_SIZE_M=[1, 16, 32, 64],
    num_warps=[4, 8],
    num_stages=[2, 3, 4, 5],
)
CACHE_CLEAR_INTERVAL = 50  # periodically release unused GPU memory during tuning


def search_space(block_shape: list[int] | None = None) -> list[dict]:
    """All configs; with fp8 blocks, only those whose K tile stays within one scale block."""
    keys, values = zip(*SEARCH_SPACE.items())
    configs = [dict(zip(keys, config)) for config in product(*values)]
    return [c for c in configs if block_shape is None or block_shape[1] % c["BLOCK_SIZE_K"] == 0]


def fp8_block_shape(path: str) -> list[int] | None:
    fp8 = Fp8Config.from_hf_config(AutoConfig.from_pretrained(path))
    return None if fp8 is None else [fp8.block_n, fp8.block_k]


def model_shape(path: str, tp_size: int, enable_expert_parallel: bool) -> tuple[int, int, int, int]:
    """Return the local expert count, local intermediate size per expert, hidden size, and experts per token."""
    config = AutoConfig.from_pretrained(path)
    E, N = config.n_routed_experts, config.moe_intermediate_size
    if enable_expert_parallel:
        assert E % tp_size == 0, f"{E} experts do not split over {tp_size} ranks"
        E //= tp_size
    else:
        assert N % tp_size == 0, f"intermediate size {N} does not split over {tp_size} ranks"
        N //= tp_size
    return E, N, config.hidden_size, config.num_experts_per_tok


def benchmark_config(
    config: dict | None,
    num_tokens: int,
    E: int,
    N: int,
    hidden_size: int,
    top_k: int,
    dtype: torch.dtype,
    num_iters: int,
    block_shape: list[int] | None = None,
) -> float:
    """Return mean microseconds per fused_experts call. Each timed replay runs 10 calls with the same routing."""
    x = torch.randn(num_tokens, hidden_size, dtype=dtype)
    gate_up_proj = torch.randn(E, 2 * N, hidden_size, dtype=dtype)
    down_proj = torch.randn(E, hidden_size, N, dtype=dtype)
    fp8: dict = {}
    if block_shape is not None:
        gate_up_proj, gate_up_scale = quantize_block_fp8(gate_up_proj, *block_shape)
        down_proj, down_scale = quantize_block_fp8(down_proj, *block_shape)
        fp8 = dict(gate_up_scale=gate_up_scale, down_scale=down_scale, block_shape=block_shape)
    gating_output = torch.randn(num_iters, num_tokens, E, dtype=torch.float32)
    # Copy each iteration's routing into the same buffers so the captured graph sees the new weights and IDs.
    topk_weights = torch.empty(num_tokens, top_k, dtype=torch.float32)
    topk_ids = torch.empty(num_tokens, top_k, dtype=torch.int32)

    def prepare(i: int):
        weights, ids = gating_output[i].softmax(dim=-1).topk(top_k, dim=-1)
        topk_weights.copy_(weights / weights.sum(dim=-1, keepdim=True))
        topk_ids.copy_(ids)

    def run():
        fused_experts(x, gate_up_proj, down_proj, topk_weights, topk_ids, silu_and_mul, config=config, **fp8)

    prepare(0)
    run()  # compile the kernels before graph capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            run()
    torch.cuda.synchronize()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    latencies = []
    for i in range(num_iters):
        prepare(i)
        torch.cuda.synchronize()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        latencies.append(start.elapsed_time(end))
    graph.reset()
    return sum(latencies) / (num_iters * 10) * 1000


def clear_cache():
    gc.collect()
    torch.cuda.empty_cache()


def tune(
    num_tokens: int, shape: tuple, dtype: torch.dtype, configs: list[dict], block_shape: list[int] | None
) -> tuple[dict, float]:
    best_config, best_time = None, float("inf")
    for i, config in enumerate(tqdm(configs, desc=f"batch {num_tokens}", leave=False)):
        try:
            # Use fewer timed replays when comparing configs.
            kernel_time = benchmark_config(config, num_tokens, *shape, dtype, num_iters=20, block_shape=block_shape)
        except triton.runtime.autotuner.OutOfResources:
            continue  # skip configs that exceed the GPU resource limit
        if kernel_time < best_time:
            best_config, best_time = config, kernel_time
        if i and i % CACHE_CLEAR_INTERVAL == 0:
            clear_cache()
    clear_cache()
    assert best_config is not None, f"no config in the search space fits batch size {num_tokens}"
    return best_config, best_time


def save_configs(configs: dict[int, dict], E: int, N: int, save_dir: str, block_shape: list[int] | None = None) -> str:
    path = os.path.join(save_dir, get_config_file_name(E, N, block_shape=block_shape))
    os.makedirs(save_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"triton_version": triton.__version__, **configs}, f, indent=4)
        f.write("\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a local checkpoint directory")
    parser.add_argument("--tp-size", "-tp", type=int, default=1)
    parser.add_argument("--enable-expert-parallel", "-enable-ep", action="store_true")
    parser.add_argument("--batch-size", type=int, nargs="+", default=BATCH_SIZES)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--save-dir", default=CONFIG_DIR, help="where --tune writes; the shipped folder by default")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_default_device("cuda")
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16
    path = os.path.expanduser(args.model)
    shape = model_shape(path, args.tp_size, args.enable_expert_parallel)
    block_shape = fp8_block_shape(path)
    E, N, hidden_size, top_k = shape
    fp8 = "" if block_shape is None else f" fp8 blocks {block_shape}"
    print(f"E={E} N={N} hidden_size={hidden_size} top_k={top_k}{fp8} on {torch.cuda.get_device_name()}")

    if not args.tune:
        for num_tokens in args.batch_size:
            config = try_get_optimal_moe_config(E, N, num_tokens, block_shape)
            kernel_time = benchmark_config(None, num_tokens, *shape, dtype, num_iters=100, block_shape=block_shape)
            print(f"batch {num_tokens}: {kernel_time:.1f} us with {config}")
        return

    configs = search_space(block_shape)
    print(f"tuning over {len(configs)} configs per batch size")
    best = {}
    for num_tokens in args.batch_size:
        best[num_tokens], kernel_time = tune(num_tokens, shape, dtype, configs, block_shape)
        print(f"[{datetime.now().ctime()}] batch {num_tokens}: {kernel_time:.1f} us with {best[num_tokens]}")
    print(f"wrote {save_configs(best, E, N, args.save_dir, block_shape)}")


if __name__ == "__main__":
    main()
