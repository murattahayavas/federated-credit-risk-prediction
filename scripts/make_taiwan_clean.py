"""Ham veriden temiz CSV + sabit train/test dosyalarını üretir.
Kullanım:  python scripts/make_taiwan_clean.py
Çıktılar (ÖLÇEKLENMEMİŞ; ölçekleme modelin pipeline'ında yapılır):
    data/processed/taiwan_clean.csv
    data/processed/taiwan_train.csv
    data/processed/taiwan_test.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import split  # noqa: E402
from src.datasets import taiwan  # noqa: E402


def main():
    raw = taiwan.load_raw()
    df = taiwan.clean(raw)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "taiwan_clean.csv", index=False)

    X_tr, X_te, y_tr, y_te = split(df, taiwan.TARGET)
    X_tr.assign(**{taiwan.TARGET: y_tr}).to_csv(out / "taiwan_train.csv", index=False)
    X_te.assign(**{taiwan.TARGET: y_te}).to_csv(out / "taiwan_test.csv", index=False)

    print(f"Ham: {raw.shape}  ->  Temiz: {df.shape}  (atılan tekrar: {len(raw) - len(df)})")
    print(f"Train: {len(X_tr)}  temerrüt oranı {y_tr.mean():.4f}")
    print(f"Test : {len(X_te)}  temerrüt oranı {y_te.mean():.4f}")


if __name__ == "__main__":
    main()
