from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 8, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1152, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def add_vector(model: nn.Module, update: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.add_(update[offset : offset + n].view_as(p))
            offset += n


def local_update(model: nn.Module, dataset: Dataset, idx: list[int], epochs: int, batch: int, lr: float) -> torch.Tensor:
    local = copy.deepcopy(model)
    before = vector(local)
    optimizer = torch.optim.SGD(local.parameters(), lr=lr)
    for _ in range(epochs):
        for x, y in DataLoader(Subset(dataset, idx), batch_size=batch, shuffle=True):
            optimizer.zero_grad()
            nn.functional.cross_entropy(local(x), y).backward()
            optimizer.step()
    return vector(local) - before


def accuracy(model: nn.Module, dataset: Dataset) -> float:
    correct = total = 0
    model.eval()
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=256):
            correct += int((model(x).argmax(1) == y).sum())
            total += len(y)
    return correct / total


def train(dataset: Dataset, partitions: list[list[int]], rounds: int, sample_rate: float, epochs: int, batch: int, lr: float, clip: float, noise: float | None, seed: int) -> tuple[nn.Module, float, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Classifier()
    started = time.perf_counter()
    transmitted = 0
    params = sum(p.numel() for p in model.parameters())
    for _ in range(rounds):
        selected = np.flatnonzero(rng.random(len(partitions)) < sample_rate).tolist()
        if not selected:
            continue
        updates = []
        for client in selected:
            update = local_update(model, dataset, partitions[client], epochs, batch, lr)
            updates.append(update * min(1.0, clip / (torch.linalg.vector_norm(update).item() + 1e-12)))
        summed = torch.stack(updates).sum(0)
        if noise is not None:
            summed += torch.randn_like(summed) * clip * noise
        add_vector(model, summed / (sample_rate * len(partitions)))
        transmitted += len(selected) * params * 4
    return model, time.perf_counter() - started, transmitted

