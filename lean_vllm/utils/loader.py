import os
import re
from glob import glob

import torch
from safetensors import safe_open
from torch import nn

from lean_vllm.layers.fp8 import FP8_DTYPE

# Checkpoints store routed experts separately; the model stacks them in gate_up_proj and down_proj,
# and an fp8 checkpoint's block scales in gate_up_proj_scale_inv and down_proj_scale_inv.
EXPERT_WEIGHT = re.compile(r"(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight(_scale_inv)?")
STACKED_EXPERT_PARAMS = {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "down_proj": "down_proj"}


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def check_fp8(param: nn.Parameter, loaded_weight: torch.Tensor, checkpoint_name: str):
    """Refuse an unquantized weight for an fp8 layer: no scale would arrive for it (modules_to_not_convert)."""
    if param.dtype == FP8_DTYPE and loaded_weight.dtype != FP8_DTYPE:
        raise ValueError(f"{checkpoint_name} is {loaded_weight.dtype}, but lean-vLLM builds its layer in fp8")


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    skipped_weight_prefixes = getattr(model, "skipped_weight_prefixes", ())
    remap_weight_name = getattr(model, "remap_weight_name", None)  # optional hook to rename or skip checkpoint weights
    loaded: set[str] = set()
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for checkpoint_name in f.keys():
                if checkpoint_name.startswith(skipped_weight_prefixes):
                    continue
                weight_name = checkpoint_name if remap_weight_name is None else remap_weight_name(checkpoint_name)
                if weight_name is None:
                    continue
                tensor = f.get_tensor(checkpoint_name)
                if expert := EXPERT_WEIGHT.fullmatch(weight_name):
                    prefix, expert_id, proj, scale = expert.groups()
                    param_name = f"{prefix}.{STACKED_EXPERT_PARAMS[proj]}{scale or ''}"
                    param = model.get_parameter(param_name)
                    check_fp8(param, tensor, checkpoint_name)
                    param.weight_loader(param, tensor, (int(expert_id), proj))  # type: ignore[attr-defined]
                    loaded.add(param_name)
                    continue
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        check_fp8(param, tensor, checkpoint_name)
                        weight_loader = param.weight_loader  # type: ignore[attr-defined]
                        weight_loader(param, tensor, shard_id)
                        loaded.add(param_name)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    check_fp8(param, tensor, checkpoint_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, tensor)
                    loaded.add(weight_name)
    check_loaded(model, loaded, path)
    for module in model.modules():  # compute derived weights once after loading
        if hasattr(module, "process_weights_after_loading"):
            module.process_weights_after_loading()  # type: ignore[operator]


def check_loaded(model: nn.Module, loaded: set[str], path: str):
    """Raise if a parameter was not loaded and does not share a data pointer with a loaded one (tied weights)."""
    loaded_storage = {model.get_parameter(name).data_ptr() for name in loaded}
    missing = [
        name
        for name, param in model.named_parameters()
        if name not in loaded and param.data_ptr() not in loaded_storage
    ]
    if missing:
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        raise ValueError(f"{path} has no weights for {len(missing)} parameters: {shown}")
