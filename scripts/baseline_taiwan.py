"""Merkezi (centralized) referans modeller - Taiwan.
Kullanım:  python scripts/baseline_taiwan.py
Her model 5 tohumla eğitilir; sonuç: results/taiwan_baseline.csv (+ _per_seed.csv)

Not: Federe öğrenmeye taşınabilecek modeller LogReg ve MLP'dir (parametre
ortalaması alınabilir). HistGradientBoosting yalnızca "merkezi tavan" referansıdır.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.common import SEEDS, build_preprocessor, evaluate, split, summarize  # noqa: E402
from src.datasets import taiwan  # noqa: E402


def models(seed):
    return {
        "LogReg (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced",
                                                random_state=seed),
        "MLP 64-32": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                   learning_rate_init=1e-3, batch_size=256, max_iter=200,
                                   early_stopping=True, n_iter_no_change=10,
                                   random_state=seed),
        "HistGB (merkezi tavan)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, early_stopping=True, random_state=seed),
    }


def main():
    df = taiwan.load_clean()
    X_tr, X_te, y_tr, y_te = split(df, taiwan.TARGET)
    rows = []
    for seed in SEEDS:
        for name, clf in models(seed).items():
            pipe = Pipeline([("prep", build_preprocessor(taiwan.CATEGORICAL, taiwan.NUMERIC)),
                             ("clf", clf)])
            t0 = time.time()
            pipe.fit(X_tr, y_tr)  # ön işleyici yalnızca train'e fit edilir
            prob = pipe.predict_proba(X_te)[:, 1]
            r = {"model": name, "seed": seed, **evaluate(y_te, prob),
                 "train_sec": time.time() - t0}
            rows.append(r)
            print(f"seed={seed}  {name:24s} AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "taiwan_baseline_per_seed.csv", index=False)
    table = summarize(rows)
    table.to_csv(out / "taiwan_baseline.csv")
    print("\n", table.to_string())


if __name__ == "__main__":
    main()
