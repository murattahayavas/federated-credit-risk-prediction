"""Give Me Some Credit data adapter. Download cs-training.csv from Kaggle manually."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / 'data' / 'raw' / 'gmsc' / 'cs-training.csv'
TARGET = 'default'
CATEGORICAL: list[str] = []
# Numeric fields are discovered at load time; columns follow the Kaggle original.


def load_clean(path: Path = RAW_CSV) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'GMSC data not found: {path}. Obtain cs-training.csv from Kaggle.')
    df = pd.read_csv(path)
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    df = df.rename(columns={'SeriousDlqin2yrs': TARGET})
    if TARGET not in df.columns:
        raise ValueError('Expected Kaggle cs-training.csv with SeriousDlqin2yrs target.')
    if df[TARGET].isna().any():
        raise ValueError('Target contains missing values.')
    return df
