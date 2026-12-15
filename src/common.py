"""
Tüm veri setleri için ortak yardımcılar: train/test ayırma, sızıntısız
ön işleme pipeline'ı ve değerlendirme ölçütleri.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEST_SIZE = 0.20
SPLIT_SEED = 42  # train/test ayrımı TÜM deneylerde sabit; model tohumları ayrıca değişir
SEEDS = [0, 1, 2, 3, 4]  # hocanın istediği 5 rastgele tohum


def split(df: pd.DataFrame, target: str, test_size=TEST_SIZE, seed=SPLIT_SEED):
    """Tabakalı train/test ayrımı. Her şeyden ÖNCE yapılır."""
    X = df.drop(columns=[target])
    y = df[target].to_numpy()
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def build_preprocessor(categorical, numeric) -> ColumnTransformer:
    """Yalnızca .fit(X_train) ile öğrenen ön işleyici.
    Federe senaryoda her istemci bunu KENDİ verisiyle fit eder (ya da
    ortak istatistikler güvenli toplama ile hesaplanır) -> ileride karar verilecek."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", StandardScaler(), numeric),
    ])


def evaluate(y_true, y_prob, threshold=0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Tohumlar üzerinden ortalama ± std tablosu."""
    df = pd.DataFrame(rows)
    metrics = [c for c in df.columns if c not in ("model", "seed")]
    g = df.groupby("model")[metrics]
    mean, std = g.mean(), g.std()
    out = mean.copy().astype(object)
    for m in metrics:
        out[m] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(mean[m], std[m])]
    return out.sort_values("roc_auc", ascending=False)
