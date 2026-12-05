import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from lean_vllm.layers.fp8 import FP8_DTYPE, block_range, cdiv, check_block_k, get_fp8_config


def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
        quantize: bool = True,  # False keeps this layer unquantized in an fp8 checkpoint
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.fp8 = get_fp8_config() if quantize else None
        if self.fp8 is None:
            self.weight = nn.Parameter(torch.empty(output_size, input_size))
        else:
            check_block_k(type(self).__name__, input_size, self.fp8.block_k)
            self.weight = nn.Parameter(torch.empty(output_size, input_size, dtype=FP8_DTYPE), requires_grad=False)
            # The checkpoint's name; despite it, w = w_q * scale.
            self.weight_scale_inv = nn.Parameter(
                torch.empty(
                    cdiv(output_size, self.fp8.block_n), cdiv(input_size, self.fp8.block_k), dtype=torch.float32
                ),
                requires_grad=False,
            )
            self.weight_scale_inv.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        self.weight.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader  # type: ignore[attr-defined]
        else:
            self.register_parameter("bias", None)

    def blocks(self, param: nn.Parameter, dim: int, offset: int, size: int) -> tuple[int, int]:
        """Map weight indices along dim to param's: the same for the weight, whole blocks for its fp8 scales."""
        if self.fp8 is None or param is not self.weight_scale_inv:
            return offset, size
        return block_range(offset, size, self.fp8.block_n if dim == 0 else self.fp8.block_k)

    def linear(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        if self.fp8 is None:
            return F.linear(x, self.weight, bias)
        return torch.ops.lean_vllm.fp8_linear(
            x, self.weight, self.weight_scale_inv, self.fp8.block_n, self.fp8.block_k, bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        quantize: bool = True,
    ):
        super().__init__(input_size, output_size, bias, quantize=quantize)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x, self.bias)


class MergedReplicatedLinear(ReplicatedLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):  # type: ignore[override]
        shard = self.blocks(param, 0, sum(self.output_sizes[:loaded_shard_id]), self.output_sizes[loaded_shard_id])
        param.data.narrow(0, *shard).copy_(loaded_weight)


class ColumnParallelLinear(LinearBase):
    tp_dim: int

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def load_shard(self, param: nn.Parameter, loaded_weight: torch.Tensor, offset: int, size: int):
        """Copy this rank's rows of loaded_weight into param's rows [offset, offset + size), in weight rows."""
        loaded_weight = loaded_weight.narrow(self.tp_dim, *self.blocks(param, 0, self.tp_rank * size, size))
        param.data.narrow(self.tp_dim, *self.blocks(param, 0, offset, size)).copy_(loaded_weight)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        self.load_shard(param, loaded_weight, 0, self.weight.size(self.tp_dim))  # split the output dimension

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):  # type: ignore[override]
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        self.load_shard(param, loaded_weight, shard_offset, shard_size)


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):  # type: ignore[override]
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        self.load_shard(param, loaded_weight, shard_offset, shard_size)


class RowParallelLinear(LinearBase):
    tp_dim: int

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if param_data.ndim == 1:
            param_data.copy_(loaded_weight)
            return
        shard_size = self.weight.size(self.tp_dim)  # split the weight along its input dimension
        loaded_weight = loaded_weight.narrow(self.tp_dim, *self.blocks(param, 1, self.tp_rank * shard_size, shard_size))
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
