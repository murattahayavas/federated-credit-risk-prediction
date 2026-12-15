"""First credit-default FedAvg demo, using Ali's Taiwan data adapter.

Run: python scripts/run_fedavg.py --dataset taiwan --clients 5 --rounds 5
Or:  python scripts/run_fedavg.py --dataset gmsc --distribution label-skew --alpha 0.5

This is a single-process SIMULATION. No cryptographic privacy guarantee.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import build_preprocessor, split
from src.datasets import taiwan, gmsc
from src.federated.fedavg import CreditMLP, fit_epochs, partition_clients, probabilities, train_round


def get_data(dataset: str, seed: int):
    ds = taiwan if dataset == 'taiwan' else gmsc
    df = ds.load_clean()
    X_full, X_test, y_full, y_test = split(df, ds.TARGET, seed=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=0.20, random_state=seed, stratify=y_full,
    )
    if dataset == 'taiwan':
        prep = build_preprocessor(taiwan.CATEGORICAL, taiwan.NUMERIC)
    else:
        prep = ColumnTransformer([('num', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), list(X_train.columns))])
    # Important limitation: this prototype fits one shared preprocessor on the
    # pooled TRAIN subset for comparable feature dimensions/normalization.
    # It does NOT model privacy-preserving preprocessing across real banks.
    X_train = prep.fit_transform(X_train).astype(np.float32)
    X_val = prep.transform(X_val).astype(np.float32)
    X_test = prep.transform(X_test).astype(np.float32)
    return (X_train, np.asarray(y_train), X_val, np.asarray(y_val),
            X_test, np.asarray(y_test))


def scores(y, prob, threshold=0.5):
    result = {
        'roc_auc': float(roc_auc_score(y, prob)),
        'pr_auc_average_precision': float(average_precision_score(y, prob)),
        'f1': float(f1_score(y, prob >= threshold, zero_division=0)),
        'recall': float(recall_score(y, prob >= threshold, zero_division=0)),
        'threshold': float(threshold),
    }
    return result


def threshold_from_validation(y, prob):
    grid = np.linspace(0.10, 0.80, 71)
    return float(max(grid, key=lambda x: f1_score(y, prob >= x, zero_division=0)))


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    X_train, y_train, X_val, y_val, X_test, y_test = get_data(args.dataset, args.seed)
    partitions = partition_clients(y_train, args.clients, mode=args.distribution,
                                   seed=args.seed, alpha=args.alpha)
    fedavg = CreditMLP(X_train.shape[1])
    initial = deepcopy(fedavg.state_dict())
    history = []
    for rnd in range(1, args.rounds + 1):
        train_round(fedavg, X_train, y_train, partitions, args.local_epochs,
                    seed=args.seed + rnd * 100)
        m = scores(y_val, probabilities(fedavg, X_val))
        history.append({'round': rnd, **m})
        print(f'round={rnd:02d}  val ROC-AUC={m["roc_auc"]:.4f}  PR-AUC={m["pr_auc_average_precision"]:.4f}')
    fed_threshold = threshold_from_validation(y_val, probabilities(fedavg, X_val))
    fed_test = scores(y_test, probabilities(fedavg, X_test), fed_threshold)

    # A preliminary central baseline, using the SAME processed train/val/test data.
    # Parameter-update budgets differ: no superiority claims from this comparison.
    central = CreditMLP(X_train.shape[1])
    central.load_state_dict(initial)
    fit_epochs(central, X_train, y_train, epochs=args.rounds * args.local_epochs,
               seed=args.seed)
    central_threshold = threshold_from_validation(y_val, probabilities(central, X_val))
    central_test = scores(y_test, probabilities(central, X_test), central_threshold)

    output = {
        'dataset': args.dataset, 'distribution': args.distribution,
        'clients': args.clients, 'rounds': args.rounds, 'local_epochs': args.local_epochs,
        'seed': args.seed, 'alpha': args.alpha if args.distribution != 'iid' else None,
        'split_sizes': {'train': len(y_train), 'validation': len(y_val), 'test': len(y_test)},
        'client_sizes': [len(p) for p in partitions],
        'client_default_rates': [float(y_train[p].mean()) for p in partitions],
        'fedavg_test': fed_test, 'central_test': central_test,
        'validation_history': history,
        'limitations': [
            'Simulated clients on one machine; no secure aggregation or DP.',
            'Shared preprocessing fitted on pooled training subset; not fully private.',
            'Central and FL optimizer-update budgets are not matched.',
            'MLP here is PyTorch; Ali baseline sklearn MLP is not a controlled comparison.',
            'Tests measured only after choosing thresholds using validation data.',
        ],
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'FedAvg TEST: {fed_test}')
    print(f'Central TEST: {central_test}')
    print(f'Results saved: {out}')
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['taiwan', 'gmsc'], default='taiwan')
    parser.add_argument('--algorithm', choices=['fedavg'], default='fedavg')
    parser.add_argument('--clients', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--local-epochs', type=int, default=1)
    parser.add_argument('--distribution', choices=['iid', 'label-skew'], default='iid')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='results/runs/fedavg_run.json')
    args = parser.parse_args()
    if args.clients < 2 or args.rounds < 1 or args.local_epochs < 1 or args.alpha <= 0:
        parser.error('clients>=2, rounds>=1, local-epochs>=1, alpha>0 required')
    run(args)


if __name__ == '__main__':
    main()
