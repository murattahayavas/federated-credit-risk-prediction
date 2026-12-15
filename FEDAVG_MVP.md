# FedAvg MVP – Taiwan and Give Me Some Credit

This experiment reuses Ali's Taiwan EDA, cleaning, fixed 80/20 split and baseline scripts. It **does not** use Taiwan as one bank and GMSC as another: each dataset produces its *own* five simulated banks from the training partition.

## Setup

```bash
python -m pip install -r requirements.txt
python scripts/run_fedavg.py --dataset taiwan --algorithm fedavg --clients 5 --distribution iid --rounds 5
python scripts/run_fedavg.py --dataset taiwan --algorithm fedavg --clients 5 --distribution label-skew --alpha 0.5 --rounds 5
python -m pytest -q
```

Data source: `src/datasets/taiwan.py` expects `data/processed/taiwan_clean.csv` (already produced by Ali's workflow). To regenerate Taiwan data from original input: `python scripts/make_taiwan_clean.py`.

**GMSC is optional until downloaded**: obtain Kaggle `cs-training.csv` and store it at `data/raw/gmsc/cs-training.csv`. Then run `python scripts/run_fedavg.py --dataset gmsc` to create a **separate** five-bank experiment; Kaggle competition terms apply.

The dataset train/test split is 80/20, seeded 42, as Ali's central benchmarks. 20% of the remaining training portion is reserved for validation, leading to approximately 64/16/20 training/validation/test. Only the training partition is split between banks. A shared preprocessing pipeline is fitted to the pooled training data **in the simulation** for consistent feature encoding and scaling, not as a privacy-preserving banking protocol. The test set is touched only after validation-based threshold selection. All comparisons here are demonstrative; full project experiments will require repeated seeds and controlled model/training budgets.

Output `results/runs/fedavg_run.json` records per-client sample counts, positive class rates, training rounds and final test metrics. These are experimental records, not a financial decision product. FedProx/FedCBA, feature-/quantity-skew and formal statistical comparison follow in later work.
