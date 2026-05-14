"""Compression techniques: PTQ (dynamic INT8), magnitude pruning, distillation."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def model_size_mb(model: nn.Module) -> float:
    """Serialize state_dict to a temp file and return size in MB."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as f:
        torch.save(model.state_dict(), f.name)
        size = Path(f.name).stat().st_size / (1024 * 1024)
    Path(f.name).unlink(missing_ok=True)
    return size


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """Dynamic PTQ: quantize Linear layers to INT8. Conv layers stay fp32 (dynamic
    quantization on Conv2d is not supported in vanilla PyTorch CPU backend)."""
    qmodel = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8
    )
    return qmodel


def magnitude_prune_filters(model: nn.Module, amount: float = 0.5) -> nn.Module:
    """Structured L2 pruning of Conv2d filters (output channels)."""
    pmodel = copy.deepcopy(model)
    for module in pmodel.modules():
        if isinstance(module, nn.Conv2d) and module.out_channels > 8:
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
            prune.remove(module, "weight")
    return pmodel
