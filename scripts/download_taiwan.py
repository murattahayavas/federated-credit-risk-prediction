"""Taiwan Credit Card Default ham verisini data/raw/ altına indirir.
Önce resmi UCI paketini (ucimlrepo) dener; olmazsa orijinal .xls'in GitHub kopyasını indirir.
Kullanım:  python scripts/download_taiwan.py
"""
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
MIRROR = ("https://raw.githubusercontent.com/MatteoM95/Default-of-Credit-Card-Clients-"
          "Dataset-Analisys/main/dataset/default%20of%20credit%20card%20clients.xls")


def main():
    if OUT.exists():
        print("Zaten var:", OUT)
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        import io, zipfile
        print("UCI'den indiriliyor...")
        data = urllib.request.urlopen(UCI_ZIP, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith(".xls"))
            OUT.write_bytes(z.read(name))
    except Exception as e:  # noqa: BLE001
        print("UCI başarısız:", e, "-> GitHub kopyası deneniyor")
        urllib.request.urlretrieve(MIRROR, OUT)
    print("Kaydedildi:", OUT)


if __name__ == "__main__":
    main()
