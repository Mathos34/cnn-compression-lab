"""Generic train and evaluate loops."""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def train_one_epoch(model, loader: DataLoader, opt, loss_fn=None) -> float:
    """Standard training epoch. tqdm is imported lazily so that callers that
    only need `distillation_loss` or `benchmark_latency` (e.g. the unit-test
    path) do not pay the tqdm install cost."""
    from tqdm import tqdm  # noqa: PLC0415

    model.train()
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    running = 0.0
    n = 0
    for x, y in tqdm(loader, leave=False):
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        running += loss.item() * x.shape[0]
        n += x.shape[0]
    return running / n


@torch.no_grad()
def evaluate(model, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        logits = model(x)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += x.shape[0]
    return correct / max(1, total)


@torch.no_grad()
def benchmark_latency(model, sample, n_iter: int = 1000, warmup: int = 50) -> float:
    """Mean inference latency in milliseconds for batch=1."""
    model.eval()
    x = sample[:1]
    for _ in range(warmup):
        model(x)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        model(x)
    return (time.perf_counter() - t0) / n_iter * 1000


def distillation_loss(student_logits, teacher_logits, targets, T: float = 4.0, alpha: float = 0.5):
    ce = F.cross_entropy(student_logits, targets)
    kd = F.kl_div(F.log_softmax(student_logits / T, dim=-1),
                  F.softmax(teacher_logits / T, dim=-1),
                  reduction="batchmean") * (T * T)
    return alpha * ce + (1 - alpha) * kd
