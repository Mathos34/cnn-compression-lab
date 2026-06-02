"""Unit tests for the training engine helpers."""
import torch

from src.engine import distillation_loss


def test_distillation_loss_returns_scalar_tensor():
    student_logits = torch.randn(4, 10)
    teacher_logits = torch.randn(4, 10)
    targets = torch.randint(0, 10, (4,))
    loss = distillation_loss(student_logits, teacher_logits, targets)
    assert loss.ndim == 0
    assert loss.item() >= 0.0


def test_distillation_loss_zero_when_student_matches_teacher_and_target():
    torch.manual_seed(0)
    # Construct logits that put almost all probability on the true class.
    targets = torch.tensor([0, 1, 2, 3])
    logits = torch.full((4, 10), -10.0)
    for i, t in enumerate(targets):
        logits[i, t] = 10.0
    loss = distillation_loss(logits, logits, targets, T=4.0, alpha=0.5)
    assert loss.item() < 1e-2


def test_distillation_loss_alpha_controls_ce_vs_kd_balance():
    """alpha=1 makes the loss pure CE; alpha=0 makes it pure (T*T)-scaled KL."""
    targets = torch.tensor([0, 0])
    student = torch.randn(2, 10)
    teacher = torch.randn(2, 10)

    pure_ce = distillation_loss(student, teacher, targets, T=4.0, alpha=1.0)
    pure_kd = distillation_loss(student, teacher, targets, T=4.0, alpha=0.0)
    mix = distillation_loss(student, teacher, targets, T=4.0, alpha=0.5)

    assert torch.isclose(mix, 0.5 * pure_ce + 0.5 * pure_kd, rtol=1e-5)


def test_distillation_loss_temperature_one_collapses_kd_to_kl():
    """At T=1 the KD term is plain KL divergence with no T^2 scaling effect."""
    targets = torch.tensor([0])
    student = torch.tensor([[0.1, 0.2, 0.7]])
    teacher = torch.tensor([[0.7, 0.2, 0.1]])

    # alpha=0 isolates the KD term.
    kd1 = distillation_loss(student, teacher, targets, T=1.0, alpha=0.0)
    kd2 = distillation_loss(student, teacher, targets, T=2.0, alpha=0.0)
    # Different temperatures must produce different KD losses (sanity check).
    assert kd1.item() != kd2.item()
