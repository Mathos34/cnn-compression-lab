"""Unit tests for the compression helpers."""
import torch.nn as nn

from src.compress import magnitude_prune_filters, model_size_mb
from src.model import TeacherCNN


def test_model_size_mb_is_positive_and_returns_float():
    model = TeacherCNN(in_ch=1)
    size = model_size_mb(model)
    assert isinstance(size, float)
    assert size > 0.0


def test_smaller_model_serializes_smaller():
    small = nn.Linear(10, 10)
    large = nn.Linear(1000, 1000)
    assert model_size_mb(small) < model_size_mb(large)


def _conv_weight_shapes(model: nn.Module) -> dict[int, tuple]:
    """Map (id, ...) of every Conv2d module to its weight shape."""
    return {i: m.weight.shape for i, m in enumerate(model.modules()) if isinstance(m, nn.Conv2d)}


def test_magnitude_prune_preserves_conv_weight_shapes():
    """L2 structured prune masks filters to zero but keeps tensor shapes."""
    model = TeacherCNN(in_ch=1)
    pruned = magnitude_prune_filters(model, amount=0.5)
    assert _conv_weight_shapes(model) == _conv_weight_shapes(pruned)


def test_magnitude_prune_zeros_some_conv_filters():
    """After a 50% structured prune at least one Conv2d should have whole zero filters."""
    model = TeacherCNN(in_ch=1)
    pruned = magnitude_prune_filters(model, amount=0.5)
    zeroed_filters = 0
    for module in pruned.modules():
        if isinstance(module, nn.Conv2d) and module.out_channels > 8:
            per_filter_norm = module.weight.detach().abs().sum(dim=(1, 2, 3))
            zeroed_filters += int((per_filter_norm == 0).sum())
    assert zeroed_filters > 0


def test_magnitude_prune_amount_zero_leaves_no_zeroed_filters():
    """With amount=0 the mask is all-ones, so no filter should end up entirely zero."""
    model = TeacherCNN(in_ch=1)
    pruned = magnitude_prune_filters(model, amount=0.0)
    for module in pruned.modules():
        if isinstance(module, nn.Conv2d) and module.out_channels > 8:
            per_filter_norm = module.weight.detach().abs().sum(dim=(1, 2, 3))
            assert (per_filter_norm == 0).sum().item() == 0
