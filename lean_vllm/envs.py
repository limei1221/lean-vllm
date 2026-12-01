"""Every environment variable lean-vLLM reads, parsed in one place and read at access."""

import os
from collections.abc import Callable
from typing import Any


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() not in ("", "0", "false")


environment_variables: dict[str, Callable[[], Any]] = {
    # Forces "cpu" or "cuda"; unset picks cuda when available, else cpu.
    "LEAN_VLLM_DEVICE": lambda: os.getenv("LEAN_VLLM_DEVICE") or None,
    # Forces an attention backend by name; unset picks the first available.
    "LEAN_VLLM_ATTENTION_BACKEND": lambda: os.getenv("LEAN_VLLM_ATTENTION_BACKEND") or None,
    # Forces "triton" or "torch" for the routed experts; unset takes Triton where it runs.
    "LEAN_VLLM_MOE_BACKEND": lambda: os.getenv("LEAN_VLLM_MOE_BACKEND") or None,
    # Steps of at most this many tokens run the shared experts on a second stream, beside the routed ones; 0 never.
    # As vLLM's VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD.
    "LEAN_VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": lambda: int(
        os.getenv("LEAN_VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", "256")
    ),
    # A folder of tuned MoE launch configs, searched before the shipped ones; as vLLM's VLLM_TUNED_CONFIG_FOLDER.
    "LEAN_VLLM_TUNED_CONFIG_FOLDER": lambda: os.getenv("LEAN_VLLM_TUNED_CONFIG_FOLDER") or None,
    # "NHD" (block, token, head, dim) or "HND" (block, head, token, dim) key/value caches; kv_transfer_config forces HND.
    # As vLLM's VLLM_KV_CACHE_LAYOUT.
    "LEAN_VLLM_KV_CACHE_LAYOUT": lambda: os.getenv("LEAN_VLLM_KV_CACHE_LAYOUT", "NHD").upper(),
    # Seconds a prefill instance holds a request's KV blocks for a decode instance to read; as VLLM_NIXL_ABORT_REQUEST_TIMEOUT.
    "LEAN_VLLM_NIXL_ABORT_REQUEST_TIMEOUT": lambda: float(os.getenv("LEAN_VLLM_NIXL_ABORT_REQUEST_TIMEOUT", "480")),
    # Enables the step-loop profiler, which writes its trace here.
    "LEAN_PROFILE_DIR": lambda: os.getenv("LEAN_PROFILE_DIR") or None,
    # Steps skipped, then steps captured.
    "LEAN_PROFILE_SKIP": lambda: int(os.getenv("LEAN_PROFILE_SKIP", "200")),
    "LEAN_PROFILE_STEPS": lambda: int(os.getenv("LEAN_PROFILE_STEPS", "200")),
    # Adds CUDA activity to the trace; clean only for offline generate.
    "LEAN_PROFILE_CUDA": lambda: _bool("LEAN_PROFILE_CUDA", False),
}


def __getattr__(name: str):
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables)
