# Taiwan Credit Card Default — EDA, temiz veri ve referans modeller

**Sorumlu:** Ali Ibayev · **Branch:** `ali/taiwan-eda`
Bitirme projesi: *Federe Öğrenme Yöntemleri ile Kredi Temerrüt Riski Tahmini ve Yöntemlerin Karşılaştırmalı Analizi*

## İçerik

```
data/raw/default_of_credit_card_clients.xls   # orijinal UCI dosyası (id=350)
data/processed/taiwan_clean.csv               # temiz veri (29.965 satır, ölçeklenmemiş)
data/processed/taiwan_train.csv / _test.csv   # sabit %80/%20 tabakalı ayrım (seed=42)
src/datasets/taiwan.py    # yükleme + temizleme (ORTAK ARAYÜZ, aşağıya bakın)
src/common.py             # split, sızıntısız ön işleyici, ölçütler, 5 tohum özeti
scripts/download_taiwan.py
scripts/make_taiwan_clean.py
scripts/baseline_taiwan.py
notebooks/01_taiwan_eda.ipynb  # çalıştırılmış EDA (çıktılarıyla)
figures/                  # EDA grafikleri (rapora doğrudan eklenebilir)
results/taiwan_baseline.csv
```

## Çalıştırma

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_taiwan.py     # ham veri zaten repoda; yoksa indirir
python scripts/make_taiwan_clean.py   # temiz CSV + train/test
python scripts/baseline_taiwan.py     # referans modeller (5 tohum, ~15 sn)
jupyter notebook notebooks/01_taiwan_eda.ipynb
```

## Temizleme kararları

| Konu | Bulgu | Karar |
|---|---|---|
| Boyut | 30.000 satır, 23 öznitelik, eksik değer yok | — |
| Tekrar | 35 satır (ID hariç) birebir aynı | Atıldı → 29.965 satır |
| Hedef | %22,1 temerrüt (dengesiz) | Ana ölçüt ROC-AUC + PR-AUC |
| EDUCATION | 0/5/6 belgelenmemiş (345 satır) | 4 = "diğer" |
| MARRIAGE | 0 belgelenmemiş (54 satır) | 3 = "diğer" |
| PAY_0 | Diğer sütunlarla ay numarası tutarsız | `PAY_1` olarak yeniden adlandırıldı |
| PAY_x | -2/-1/0/1..8, sıralı anlam | Sayısal bırakıldı |
| Tutarlar | Çok çarpık, negatif faturalar var | Korundu; StandardScaler |

### Veri sızıntısı nasıl önlendi
1. `clean()` yalnızca satır bazlı işlem yapar; veriden ortalama, ölçek vb. **öğrenmez**.
2. Train/test ayrımı her şeyden önce, tabakalı ve sabit tohumla (42) yapılır.
3. One-hot ve StandardScaler bir sklearn `Pipeline` içindedir ve **yalnızca train'e fit edilir**.
4. Tekrar eden satırlar ayrımdan önce atılır; aynı satır hem train'de hem test'te olmaz.

İlk FedAvg simülasyonunda aynı özellik uzayını sağlamak için ortak ön işleyici yalnızca birleştirilmiş eğitim alt kümesine fit edilmektedir. Gerçek bankalar arası mahremiyet koruyan ön işleme henüz uygulanmamıştır.

## Referans model sonuçları (merkezi, test kümesi, 5 tohum ortalaması ± std)

| Model | ROC-AUC | PR-AUC | F1 | Recall | FL'ye uygun mu? |
|---|---|---|---|---|---|
| HistGradientBoosting | 0.7733 ± 0.0015 | 0.5532 ± 0.0025 | 0.466 | 0.357 | Hayır (yalnızca merkezi tavan) |
| **MLP (64-32)** | **0.7627 ± 0.0042** | **0.5350 ± 0.0039** | 0.470 | 0.366 | **Evet** |
| Lojistik regresyon (balanced) | 0.7191 ± 0.0000 | 0.5031 ± 0.0000 | 0.469 | 0.632 | Evet |

F1, Recall ve Precision 0,5 eşiğiyle hesaplandı. LogReg'in recall değeri, `class_weight="balanced"` kullanıldığı için yüksek çıkıyor.

### Model önerisi
- **Ana model: MLP (64-32).** Federe öğrenmeye taşınabilen modeller arasında en iyisi. Hocanın görev listesindeki MLP ile de uyumlu. Ağaç modeliyle farkı yalnızca ~0,01 AUC.
- **Basit referans: Lojistik regresyon.** FedAvg'nin en kolay test edildiği model.
- **HistGB** FedAvg ile parametre ortalaması alınamadığı için yalnızca merkezi "tavan" olarak raporlanır.
- FL aşamasında MLP, aynı mimariyle PyTorch'a taşınacak (Flower ile simülasyon).

## Ortak kod önerisi (Taha / Halil)

Her veri seti aynı arayüzü sağlarsa model, FL ve deney kodu tek ve ortak olur:

```python
# src/datasets/<veri_seti>.py
TARGET = "default"           # hedef sütun adı herkes için aynı
CATEGORICAL = [...]          # one-hot yapılacak sütunlar
NUMERIC = [...]              # ölçeklenecek sütunlar
def load_raw() -> pd.DataFrame: ...
def clean(df) -> pd.DataFrame: ...   # satır bazlı, istatistik öğrenmeyen
def load_clean() -> pd.DataFrame: ...
```

Sonra `src/common.py` içindeki `split`, `build_preprocessor`, `evaluate` ve `SEEDS` herkes tarafından aynen kullanılır.
Home Credit ve Give Me Some Credit'te eksik değer olduğu için imputation (doldurma) da `build_preprocessor` içine, yalnızca train'e fit edilecek şekilde eklenmelidir.

## FedAvg ilk çalışan demo

Komutlar ve sınırlılıklar için [FEDAVG_MVP.md](FEDAVG_MVP.md) dosyasına bakın. Ali'nin merkezi sklearn MLP sonuçları PyTorch FedAvg ile eğitim protokolü eşitlenmeden birebir yöntem karşılaştırması sayılamaz.
