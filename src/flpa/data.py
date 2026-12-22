from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import TensorDataset


def synthetic_dataset(n: int, seed: int) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.randn(n, 1, 28, 28, generator=g) * 0.4
    x[:, 0, y * 2 + 2, :] += 1.0
    return TensorDataset(x, y)


def partition(labels: np.ndarray, clients: int, kind: str, alpha: float, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    if kind == "iid":
        return [x.tolist() for x in np.array_split(rng.permutation(len(labels)), clients)]
    if kind != "dirichlet" or alpha <= 0:
        raise ValueError("invalid partition")
    out: list[list[int]] = [[] for _ in range(clients)]
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        cuts = (np.cumsum(rng.dirichlet(np.full(clients, alpha)))[:-1] * len(idx)).astype(int)
        for client, chunk in enumerate(np.split(idx, cuts)):
            out[client].extend(chunk.tolist())
    return out

