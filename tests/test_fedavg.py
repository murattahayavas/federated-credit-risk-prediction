import numpy as np
import pytest
import torch
from src.federated.fedavg import CreditMLP, partition_clients, aggregate, train_round


def test_iid_disjoint_full_and_deterministic():
    y = np.array([0] * 100 + [1] * 25)
    a = partition_clients(y, 5, seed=42)
    b = partition_clients(y, 5, seed=42)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    assert sorted(np.concatenate(a).tolist()) == list(range(len(y)))
    assert all(len(x) == 25 for x in a)


def test_label_skew_full_coverage():
    y = np.array([0] * 200 + [1] * 80)
    chunks = partition_clients(y, 5, 'label-skew', seed=7, alpha=.5)
    assert sorted(np.concatenate(chunks).tolist()) == list(range(len(y)))
    assert min(len(x) for x in chunks) >= 2


def test_weighted_fedavg_aggregation():
    result = aggregate([{'weight': torch.tensor([2., 4.])},
                        {'weight': torch.tensor([6., 8.])}], [1, 3])
    assert torch.allclose(result['weight'], torch.tensor([5., 7.]))
    with pytest.raises(ValueError):
        aggregate([], [])


def test_training_round_updates_model():
    torch.manual_seed(0)
    X = np.random.default_rng(42).normal(size=(80, 4)).astype('float32')
    y = (X[:, 0] > 0).astype('int64')
    partitions = partition_clients(y, 5, seed=42)
    model = CreditMLP(4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    train_round(model, X, y, partitions, epochs=1, seed=42)
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items())
