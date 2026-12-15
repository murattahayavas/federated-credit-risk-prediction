"""Minimal horizontal FedAvg on simulated clients (no privacy guarantee)."""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CreditMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def partition_clients(y, n_clients: int, mode: str = 'iid', seed: int = 42,
                      alpha: float = 0.5, min_size: int = 2):
    """Disjoint, exhaustive indices of training data. IID or label-skew Non-IID."""
    y = np.asarray(y)
    if n_clients < 2 or len(y) < n_clients * min_size:
        raise ValueError('Insufficient samples for the requested clients.')
    if mode not in {'iid', 'label-skew'} or (mode == 'label-skew' and alpha <= 0):
        raise ValueError('mode must be iid/label-skew and alpha > 0.')
    rng = np.random.default_rng(seed)
    for _ in range(100):
        chunks = [[] for _ in range(n_clients)]
        for label in np.unique(y):
            idx = np.flatnonzero(y == label)
            rng.shuffle(idx)
            if mode == 'iid':
                pieces = np.array_split(idx, n_clients)
            else:
                probabilities = rng.dirichlet(np.full(n_clients, alpha))
                cut = (np.cumsum(probabilities)[:-1] * len(idx)).astype(int)
                pieces = np.split(idx, cut)
            for i, piece in enumerate(pieces):
                chunks[i].extend(piece.tolist())
        if min(map(len, chunks)) >= min_size:
            out = [rng.permutation(np.array(c, dtype=np.int64)) for c in chunks]
            combined = np.concatenate(out)
            assert len(combined) == len(y) and len(np.unique(combined)) == len(y)
            return out
    raise ValueError('Could not generate nonempty client partitions; increase alpha.')


def aggregate(state_dicts: list[dict], sizes: list[int]) -> dict:
    """FedAvg weighted by the number of examples at each client."""
    if not state_dicts or len(state_dicts) != len(sizes) or min(sizes) < 1:
        raise ValueError('Nonempty client states and positive sizes required.')
    if any(s.keys() != state_dicts[0].keys() for s in state_dicts):
        raise ValueError('All clients must share the same model architecture.')
    weight_sum = float(sum(sizes))
    return {name: sum(state[name].detach().clone() * (n / weight_sum)
                      for state, n in zip(state_dicts, sizes))
            for name in state_dicts[0]}


def fit_epochs(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int,
               seed: int, learning_rate: float = 0.001, batch_size: int = 128):
    if epochs <= 0 or len(X) != len(y) or len(X) == 0:
        raise ValueError('Invalid dataset or epochs.')
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                      torch.as_tensor(y, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


def train_round(global_model: nn.Module, X: np.ndarray, y: np.ndarray,
                partitions: list[np.ndarray], epochs: int, seed: int):
    states, sizes = [], []
    for cid, idx in enumerate(partitions):
        local = fit_epochs(deepcopy(global_model), X[idx], y[idx], epochs,
                           seed=seed + cid)
        states.append(deepcopy(local.state_dict()))
        sizes.append(len(idx))
    global_model.load_state_dict(aggregate(states, sizes))
    return global_model


def probabilities(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()
