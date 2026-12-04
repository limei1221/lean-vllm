"""Block-quantized FP8 weights in DeepSeek-V3 and Qwen3-FP8 checkpoints.

The e4m3 weights in each block_n x block_k tile share one fp32 scale from `weight_scale_inv`.
Multiply the stored weights by that scale to dequantize them. Each token's activations are quantized
in groups of block_k values. The Triton matmul reads both inputs in FP8 (W8A8). The torch fallback
dequantizes both inputs before multiplying them.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max
EPS = 1e-10  # keeps the scale positive even when all values are zero

_IMPORT_ERROR: ImportError | None = None
try:
    import triton
    import triton.language as tl
except ImportError as e:  # the cuda extra installs Triton
    _IMPORT_ERROR = e
else:

    @triton.jit
    def per_token_group_quant_kernel(
        x_ptr, x_q_ptr, x_s_ptr, groups_per_row, stride_x, group_size, eps, FP8_MAX: tl.constexpr, BLOCK: tl.constexpr
    ):
        """Quantize one group in one row and store its fp8 values and fp32 scale."""
        group = tl.program_id(0)
        row, col = group // groups_per_row, group % groups_per_row
        cols = tl.arange(0, BLOCK)
        mask = cols < group_size
        x = tl.load(x_ptr + row.to(tl.int64) * stride_x + col * group_size + cols, mask=mask, other=0.0)
        x = x.to(tl.float32)
        # Multiply by 1 / FP8_MAX as the torch path does; fast division can round differently at an fp8 boundary.
        scale = tl.maximum(tl.max(tl.abs(x)), eps) * (1.0 / FP8_MAX)
        x_q = tl.clamp(x / scale, -FP8_MAX, FP8_MAX)
        tl.store(x_q_ptr + group.to(tl.int64) * group_size + cols, x_q.to(x_q_ptr.dtype.element_ty), mask=mask)
        tl.store(x_s_ptr + group, scale)

    @triton.jit
    def block_fp8_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        a_s_ptr,
        b_s_ptr,
        M,
        N,
        K,
        stride_am,
        stride_bn,
        stride_cm,
        stride_a_s,
        stride_b_s,
        GROUP_N: tl.constexpr,
        GROUP_K: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Compute one output tile of C = A @ B.T using vLLM's _w8a8_triton_block_scaled_mm approach.

        BLOCK_SIZE_K divides GROUP_K, so each step along K stays within one quantization group.
        Scale each partial dot product by the activation scale for its row and the weight scale for its block.
        """
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        first_pid_m = (pid // num_pid_in_group) * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        # pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # Wrap row and column indices for edge tile loads. The store below masks out-of-bounds outputs.
        offs_m = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
        b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None]
        a_s_ptrs = a_s_ptr + offs_m * stride_a_s
        b_s_ptrs = b_s_ptr + (offs_n // GROUP_N) * stride_b_s

        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_SIZE_K)):
            k_mask = offs_k < K - k * BLOCK_SIZE_K
            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            k_group = k * BLOCK_SIZE_K // GROUP_K
            a_s = tl.load(a_s_ptrs + k_group)
            b_s = tl.load(b_s_ptrs + k_group)
            acc += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
            a_ptrs += BLOCK_SIZE_K
            b_ptrs += BLOCK_SIZE_K

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_mask = (offs_cm < M)[:, None] & (offs_cn < N)[None, :]
        tl.store(c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :], acc.to(c_ptr.dtype.element_ty), mask=c_mask)


@dataclass(frozen=True)
class Fp8Config:
    block_n: int
    block_k: int

    @classmethod
    def from_hf_config(cls, hf_config) -> "Fp8Config | None":
        """Read the fp8 block sizes; None if unquantized, ValueError if not block-wise dynamic e4m3 fp8."""
        quant = getattr(hf_config, "quantization_config", None)
        if quant is None:
            return None
        if not isinstance(quant, dict):
            quant = quant.to_dict()
        method = quant.get("quant_method")
        if method != "fp8":
            raise ValueError(f"unsupported quantization {method!r}; only block-wise fp8 is supported")
        block = quant.get("weight_block_size")
        if not block or len(block) != 2:
            raise ValueError("fp8 with per-tensor or per-channel scales is not supported, only weight_block_size")
        if quant.get("activation_scheme", "dynamic") != "dynamic":
            raise ValueError("fp8 with static activation scales is not supported")
        if quant.get("fmt", "e4m3") != "e4m3":
            raise ValueError(f"unsupported fp8 format {quant['fmt']!r}, expected e4m3")
        return cls(*block)


_current: Fp8Config | None = None


@contextmanager
def set_fp8_config(config: Fp8Config | None) -> Iterator[None]:
    """Set the fp8 config for layer construction and restore the previous config on exit."""
    global _current
    previous, _current = _current, config
    try:
        yield
    finally:
        _current = previous


def get_fp8_config() -> Fp8Config | None:
    return _current


def cdiv(a: int, b: int) -> int:
    return -(a // -b)


def block_range(offset: int, size: int, block: int) -> tuple[int, int]:
    """Return the first block index and block count for a block-aligned shard; block 1 returns offset and size."""
    if offset % block:
        raise ValueError(f"a weight shard starting at {offset} does not start on a {block}-wide fp8 block")
    return offset // block, cdiv(size, block)


def check_block_k(name: str, input_size: int, block_k: int):
    """Activations quantize in whole groups of block_k, so a weight's input width must hold whole blocks."""
    if input_size % block_k:
        raise ValueError(f"{name} has {input_size} input columns, not a multiple of the fp8 block width {block_k}")


def check_device(device: torch.device):
    """Triton compiles e4m3 fp8 only for compute capability 8.9 (Ada) and newer."""
    if device.type == "cuda" and (capability := torch.cuda.get_device_capability(device)) < (8, 9):
        raise ValueError(f"block fp8 needs a GPU with compute capability 8.9 or newer, not {capability}")


def use_triton(x: torch.Tensor) -> bool:
    return _IMPORT_ERROR is None and x.is_cuda


def quantize_block_fp8(weight: torch.Tensor, block_n: int, block_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., N, K] weights to fp8 with one scale per tile, as a checkpoint stores them."""
    *lead, n, k = weight.shape
    padded = F.pad(weight.float(), (0, cdiv(k, block_k) * block_k - k, 0, cdiv(n, block_n) * block_n - n))
    tiles = padded.view(*lead, cdiv(n, block_n), block_n, cdiv(k, block_k), block_k)
    scale = tiles.abs().amax(dim=(-3, -1)).clamp(min=EPS) / FP8_MAX  # [..., cdiv(n, block_n), cdiv(k, block_k)]
    w_q = (tiles / scale[..., :, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return w_q.view(padded.shape)[..., :n, :k].contiguous(), scale


def dequantize_block_fp8(weight: torch.Tensor, scale: torch.Tensor, block_n: int, block_k: int, dtype: torch.dtype):
    """Multiply each fp8 weight by its tile's scale and cast the result to dtype."""
    n, k = weight.shape[-2:]
    scale = scale.repeat_interleave(block_n, dim=-2)[..., :n, :].repeat_interleave(block_k, dim=-1)[..., :k]
    return (weight.float() * scale).to(dtype)


def per_token_group_quant_fp8_torch(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize groups along the last dimension. Return fp8 values shaped like x and one fp32 scale per group."""
    groups = x.float().unflatten(-1, (-1, group_size))  # [..., K // group_size, group_size]
    x_s = groups.abs().amax(dim=-1, keepdim=True).clamp(min=EPS) * (1.0 / FP8_MAX)  # [..., K // group_size, 1]
    x_q = (groups / x_s).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)  # [..., K // group_size, group_size]
    return x_q.flatten(-2), x_s.squeeze(-1)


def per_token_group_quant_fp8(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize groups within each row. The Triton path accepts [M, K] tensors with unit column stride."""
    assert x.size(-1) % group_size == 0, f"{x.size(-1)} columns do not split into groups of {group_size}"
    if not use_triton(x):
        return per_token_group_quant_fp8_torch(x, group_size)
    assert x.dim() == 2 and x.stride(-1) == 1
    m, k = x.shape
    x_q = torch.empty(m, k, dtype=FP8_DTYPE, device=x.device)
    x_s = torch.empty(m, k // group_size, dtype=torch.float32, device=x.device)
    if m:
        per_token_group_quant_kernel[(x_s.numel(),)](
            x,
            x_q,
            x_s,
            k // group_size,
            x.stride(0),
            group_size,
            EPS,
            FP8_MAX,
            BLOCK=triton.next_power_of_2(group_size),
        )
    return x_q, x_s


def fake_quant_fp8(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Quantize each activation group to fp8, then dequantize it back to x.dtype."""
    x_q, x_s = per_token_group_quant_fp8_torch(x, group_size)
    return (x_q.float().unflatten(-1, (-1, group_size)) * x_s.unsqueeze(-1)).flatten(-2).to(x.dtype)


def block_fp8_matmul(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    b_q: torch.Tensor,
    b_s: torch.Tensor,
    block_n: int,
    block_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """C [M, N] = A [M, K] @ B [N, K].T with A in per-token groups of block_k and B in block_n x block_k tiles."""
    m, k = a_q.shape
    n = b_q.size(0)
    c = torch.empty(m, n, dtype=out_dtype, device=a_q.device)
    if not m:
        return c
    # vLLM's fallback when no tuned config exists for the shape; lean-vLLM ships none yet.
    config = dict(
        BLOCK_SIZE_M=64, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k, GROUP_SIZE_M=32, num_warps=4, num_stages=2
    )
    grid = (triton.cdiv(m, config["BLOCK_SIZE_M"]) * triton.cdiv(n, config["BLOCK_SIZE_N"]),)
    block_fp8_matmul_kernel[grid](
        a_q, b_q, c, a_s, b_s, m, n, k, a_q.stride(0), b_q.stride(0), c.stride(0), a_s.stride(0), b_s.stride(0),
        GROUP_N=block_n, GROUP_K=block_k, **config,
    )  # fmt: skip
    return c


# Register a custom op so torch.compile treats the fp8 linear operation as a single call.
@torch.library.custom_op("lean_vllm::fp8_linear", mutates_args=())
def fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_n: int,
    block_k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """F.linear with block-quantized fp8 weights, quantizing x per token in groups of block_k."""
    x_2d = x.reshape(-1, x.size(-1))
    x_q, x_s = per_token_group_quant_fp8(x_2d, block_k)
    if use_triton(x):
        y = block_fp8_matmul(x_q, x_s, weight, weight_scale, block_n, block_k, x.dtype)
    else:  # dequantize both inputs before the fp32 matmul
        x_deq = (x_q.float().unflatten(-1, (-1, block_k)) * x_s.unsqueeze(-1)).flatten(-2)
        y = (x_deq @ dequantize_block_fp8(weight, weight_scale, block_n, block_k, torch.float32).T).to(x.dtype)
    if bias is not None:
        y = y + bias
    return y.view(*x.shape[:-1], weight.size(0))


@fp8_linear.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_n: int,
    block_k: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty(*x.shape[:-1], weight.size(0))
