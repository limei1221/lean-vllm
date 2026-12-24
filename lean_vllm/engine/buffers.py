"""Host-to-device copies that never wait for the device.

Each copy goes through a temporary pinned tensor. PyTorch's pinned allocator holds that memory until the copy ends, so
the host may change its own data at once and no step needs an event to guard reused staging buffers.
"""

import numpy as np
import torch

NUMPY_DTYPES = {torch.int32: np.int32, torch.int64: np.int64, torch.float32: np.float32}


def copy_to_device(values: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(values)
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.clone().to(device)


def upload(arrays: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Copy 1-D integer arrays in one transfer. Return int64 views of the packed device tensor."""
    packed = copy_to_device(np.concatenate(list(arrays.values()), dtype=np.int64), device)
    return dict(zip(arrays, packed.split([len(values) for values in arrays.values()])))


def add_rows(tensor: torch.Tensor, num_rows: int) -> torch.Tensor:
    return torch.cat([tensor, tensor.new_zeros(num_rows, *tensor.shape[1:])])


class HostTensor:
    """Small per-request values that only the host writes, copied whole to the device after a change."""

    def __init__(self, num_rows: int, dtype: torch.dtype, device: torch.device):
        self.host = np.zeros(num_rows, NUMPY_DTYPES[dtype])
        self.tensor = copy_to_device(self.host, device)
        self._dirty = False

    def __setitem__(self, row: int, value: float):
        self.host[row] = value
        self._dirty = True

    def apply(self):
        if self._dirty:
            self.tensor = copy_to_device(self.host, self.tensor.device)
            self._dirty = False

    def grow(self, num_rows: int):
        self.host = np.concatenate([self.host, np.zeros(num_rows, self.host.dtype)])
        self._dirty = True


class StagedWriteTensor:
    """A device tensor of shape [rows] or [rows, width] that the host updates by ragged row segments.

    stage() records a segment on the host. apply() packs all of them into one copy and writes them with one kernel.
    Two segments staged together must not overlap. The device may also write the tensor between steps.
    """

    def __init__(self, size: tuple[int, ...], dtype: torch.dtype, device: torch.device):
        self.tensor = torch.zeros(size, dtype=dtype, device=device)
        self.width = size[1] if len(size) > 1 else 1
        self._offsets: list[int] = []  # flat index where each staged segment starts
        self._lens: list[int] = []
        self._values: list[int] = []

    def stage(self, row: int, start: int, values: list[int]):
        assert start + len(values) <= self.width, "a staged write runs past its row"
        if values:
            self._offsets.append(row * self.width + start)
            self._lens.append(len(values))
            self._values.extend(values)

    def apply(self):
        if not self._lens:
            return
        lens = np.array(self._lens)
        first = np.cumsum(lens) - lens
        index = np.arange(len(self._values)) + np.repeat(np.array(self._offsets) - first, lens)
        staged = upload({"index": index, "values": np.array(self._values, np.int64)}, self.tensor.device)
        self.tensor.view(-1).index_copy_(0, staged["index"], staged["values"].to(self.tensor.dtype))
        self._offsets, self._lens, self._values = [], [], []

    def grow(self, num_rows: int):
        self.tensor = add_rows(self.tensor, num_rows)
