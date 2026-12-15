"""
Taiwan Credit Card Default (UCI id=350) veri seti.

Ortak arayüz (Home Credit ve Give Me Some Credit modülleri de aynısını sağlamalı):
    load_raw()        -> ham DataFrame
    clean(df)         -> temiz DataFrame (satır bazlı, istatistik ÖĞRENMEYEN işlemler)
    load_clean()      -> data/processed/taiwan_clean.csv'yi okur (yoksa üretir)
    TARGET            -> hedef sütun adı ("default")
    CATEGORICAL, NUMERIC -> öznitelik listeleri (src/common.py içindeki
                           build_preprocessor() bunları kullanır)

ÖNEMLİ (veri sızıntısı): clean() hiçbir ortalama/ölçek/kantil öğrenmez.
Ölçekleme ve one-hot kodlama yalnızca eğitim verisine fit edilen
sklearn Pipeline'ı içinde yapılır (src/common.py).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_XLS = ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
CLEAN_CSV = ROOT / "data" / "processed" / "taiwan_clean.csv"

TARGET = "default"

PAY_STATUS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
NUMERIC = ["LIMIT_BAL", "AGE"] + PAY_STATUS + BILL_AMT + PAY_AMT


def load_raw(path: Path = RAW_XLS) -> pd.DataFrame:
    """Orijinal UCI .xls dosyasını okur (ilk satır X1..X23 başlıkları, atlanır)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Önce: python scripts/download_taiwan.py"
        )
    return pd.read_excel(path, header=1)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Satır bazlı temizlik. Veri setinden istatistik öğrenmez -> sızıntı yok."""
    df = df.copy()

    # 1) Ad düzeltmeleri: PAY_0 -> PAY_1 (BILL_AMT1/PAY_AMT1 ile aynı ay: Eylül 2005)
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})

    # 2) ID modele girmez
    df = df.drop(columns=["ID"])

    # 3) Belgelenmemiş kategoriler:
    #    EDUCATION: 1=lisansüstü, 2=üniversite, 3=lise, 4=diğer; 0/5/6 belgelenmemiş -> 4 (diğer)
    #    MARRIAGE : 1=evli, 2=bekar, 3=diğer; 0 belgelenmemiş -> 3 (diğer)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # 4) PAY_x: -2 (kullanım yok), -1 (zamanında ödeme), 0 (döner kredi kullanımı),
    #    1..8 (ay cinsinden gecikme). Sıralı anlam taşıdığı için sayısal bırakılır.

    # 5) Tam tekrar eden satırlar (ID hariç) atılır: aynı satırın hem train hem
    #    test'e düşmesi iyimser (sızıntılı) sonuç verir.
    df = df.drop_duplicates().reset_index(drop=True)

    # 6) Tipler
    for c in CATEGORICAL:
        df[c] = df[c].astype(int)
    df[TARGET] = df[TARGET].astype(int)

    return df[CATEGORICAL + NUMERIC + [TARGET]]


def load_clean(path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Temiz CSV'yi okur; yoksa ham veriden üretip kaydeder."""
    path = Path(path)
    if not path.exists():
        df = clean(load_raw())
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)
