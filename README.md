# AI4I 2020 — Kestirimci Bakımda Makine Arızası Sınıflandırması

Bu proje, makine sensör ölçümlerinden `Machine failure` hedefini tahmin eden modüler ve tekrarlanabilir bir sınıflandırma çalışmasıdır. Amaç, AI4I 2020 veri kümesinde beş sınıflandırıcıyı aynı eğitim/test ve çapraz doğrulama düzeninde karşılaştırmak; özellik mühendisliği, sınıf dengesizliği ve açıklanabilirlik sonuçlarını incelemektir. Bu çalışma bir üretim bakım sistemi ya da gerçek zamanlı tahmin hizmeti değildir.

## Veri kümesi ve kaynak

Proje, UCI Machine Learning Repository’de yayımlanan [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) veri kümesini kullanır. UCI veri kümesini gerçek endüstrideki kestirimci bakım verilerini yansıtan **sentetik** bir örnek olarak tanımlar. Kaynakta 10.000 kayıt bulunur; bu projede `Machine failure` hedefi 339 arızalı ve 9.661 normal kayıttan oluşur (%3,39 arıza).

Model girdileri:

| Alan | Açıklama |
|---|---|
| `Type` | Ürün tipi (kategorik: L, M veya H) |
| `Air temperature [K]` | Hava sıcaklığı (K) |
| `Process temperature [K]` | İşlem sıcaklığı (K) |
| `Rotational speed [rpm]` | Dönüş hızı (rpm) |
| `Torque [Nm]` | Tork (Nm) |
| `Tool wear [min]` | Takım aşınması (dakika) |

Tahmin hedefi `Machine failure` sütunundaki ikili etikettir. Kaynak dosyada ayrıca `UDI`, `Product ID` ve beş arıza modu sütunu (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) bulunur. Bunlar model girdisi yapılmaz. Proje, UCI’nin belirttiği veri kümesi tanımını ve atıf/lisans bilgilerini kaynak sayfasında tutar.

### Veri dosyasını hazırlama

UCI sayfasından AI4I 2020 veri kümesini indirip arşivden çıkan `ai4i2020.csv` dosyasını yerel proje kopyasında şu konuma koyun:

```text
data/raw/ai4i2020.csv
```

Uygulama varsayılan olarak bu konumu kullanır ve modelleme öncesinde CSV’nin SHA-256 özetini kaynak dosyayla karşılaştırır. Beklenen özet `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` değeridir. Dosya yoksa ya da içerik beklenen kaynak dosyayla eşleşmiyorsa çalışma durur. Veri dosyasını paylaşmadan projeyi teslim ediyorsanız, alıcının çalıştırmadan önce CSV’yi UCI’den edinip bu konuma yerleştirmesi gerektiğini README ile birlikte belirtin.

## Veri sızıntısını önleme ve değerlendirme tasarımı

- Girdi sütunları açık bir izin listesiyle seçilir. `UDI`, `Product ID`, hedef (`Machine failure`) ve arıza modu bayrakları dışarıda tutulur. Hedef, arıza modu sütunlarından yeniden oluşturulmaz. Kaynak dosyada bu bayrakların birleşimiyle hedef arasında 27 satır uyuşmazlık bulunur; proje kaynak hedef sütununu korur ve uyuşmazlığı raporlar.
- Seed `42` ile stratified %80/%20 eğitim/test bölmesi yapılır: 8.000 eğitim, 2.000 test kaydı. Test kümesi model veya hiperparametre seçimi için kullanılmaz.
- Hiperparametre araması yalnızca eğitim kümesinde, karıştırılmış 5 katlı `StratifiedKFold` kullanır. Seçim ölçütü pozitif sınıf F1’idir; tahmin eşiği `0.5` olarak kalır.
- Özellik üretimi, eksik değer doldurma, ölçekleme, kategorik kodlama ve varsa `RandomOverSampler`, imbalanced-learn pipeline’ı içindedir. Böylece bu adımlar her CV katında yalnızca ilgili eğitim bölümüne uydurulur; doğrulama ve test satırları üzerinde örnek çoğaltma yapılmaz.
- Sayısal alanlarda medyan ile doldurma ve `StandardScaler`; `Type` için en sık değer ile doldurma ve `OneHotEncoder` uygulanır. Üretilen iki özellik işlem-hava sıcaklık farkı (`Process temperature - Air temperature`) ve mekanik güç (`Torque × Rotational speed × 2π/60`) değerleridir.

## Proje yapısı

```text
data/raw/ai4i2020.csv          UCI kaynak CSV’si (teslim ZIP’ine konmaz)
src/ai4i/
  __main__.py                  Komut satırı girişi
  config.py                    Hedef, sütun listeleri, seed ve kaynak özeti
  data_loader.py               CSV okuma, SHA-256 kontrolü ve girdi seçimi
  data_validation.py           Şema ve veri kalitesi özetleri
  feature_engineering.py       Türetilmiş sensör özellikleri
  preprocessing.py             Ön işleme ve örnekleme pipeline’ı
  models.py                    Beş model ailesi ve arama ızgaraları
  training.py                  Bölme, çapraz doğrulama ve model seçimi
  evaluation.py                Sınıflandırma ölçütleri ve bootstrap aralıkları
  experiments.py               Kontrollü ablation ve sıralı holdout
  explainability.py            Permütasyon önemi ve SHAP
  visualization.py             Grafik üretimi
  orchestration.py             Uçtan uca çalıştırma ve doğrulama metaverisi
tests/test_core.py             Veri, dönüşüm, bölme ve metrik testleri
notebooks/01_project_walkthrough.ipynb  Türkçe proje inceleme notebook’u
source_reference/              Sağlanan eski proje.py ve proje.ipynb kopyaları
outputs/                        Çalıştırma tabloları, JSON özetleri ve grafikler
reports/                        Rapor çıktıları için klasör
report/                         Rapor ve kontrol belgeleri
pyproject.toml                  Paketleme ve Python sürüm gereksinimi
requirements.txt                Sabitlenmiş Python bağımlılıkları
METHODOLOGICAL_NOTES.md          Yöntem tercihleri ve yorumlama sınırları
```

`source_reference/` altındaki `proje.py` ve `proje.ipynb`, sağlanan eski kaynak dosyalarıdır; yeni modüler uygulamanın çıktısı değildir. Güncel uygulama `src/ai4i/` altındadır.

## Kurulum

Python 3.11 veya üzeri gerekir. Bağımlılık sürümleri `requirements.txt` içinde sabitlenmiştir. Komutları proje kök dizininde çalıştırın.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Çalıştırma

Önce CSV’nin `data/raw/ai4i2020.csv` konumunda olduğunu doğrulayın. Proje kökünden başlatın:

```bash
python -m ai4i --data data/raw/ai4i2020.csv --output outputs
```

`--data` ve `--output` seçenekleri `src/ai4i/__main__.py` içinde tanımlıdır; aynı zamanda varsayılan yolları da bunlardır. Tam çalışma beş model için grid search, kontrollü deneyleri, sıralı holdout’u, permütasyon önemini, SHAP açıklamalarını ve grafikleri üretir; birkaç dakika sürebilir. SHA-256 kontrolü varsayılan olarak açıktır. Çalıştırma sonuçları verilen çıktı klasörüne yazılır; `outputs/` klasörü teslim ZIP’inde yoksa komut bu klasörü oluşturur.

## Notebook kullanımı

Güncel anlatım notebook’u `notebooks/01_project_walkthrough.ipynb` dosyasıdır. Önce bağımlılıkları kurun, ardından JupyterLab’i **proje kök dizininden** açın:

```bash
jupyter lab notebooks/01_project_walkthrough.ipynb
```

Notebook’ta **Run All / Tümünü Çalıştır** seçeneğini kullanın. Notebook proje kökünü ve `data/raw/ai4i2020.csv` dosyasını burada arar. `outputs/` içinde `run_metadata.json` ve `model_comparison.csv` varsa tamamlanmış kayıtlı sonuçları yükler; bu dosyalar yoksa tam çalışmayı başlatır. Grafik hücrelerinin görünmesi için gerekli `outputs/figures/` dosyaları da bulunmalıdır; ZIP’te yoklarsa önce yukarıdaki komutla üretin.


## Mevcut çıktıların özeti

Projedeki mevcut `outputs/` sonuçları 24 Kasım 2026 tarihli çalıştırma kaydından alınmıştır (`outputs/run_metadata.json`). Seed `42` ile seçilen model, eğitim çapraz doğrulama pozitif sınıf F1’ine göre **Gradient Boosting**’dir. Test kümesinde raporlanan değerler:

| Ölçüt | Sonuç |
|---|---:|
| Eğitim CV F1 (5 katlı, seçilmiş model) | 0,8331 |
| Test precision | 0,9464 |
| Test recall | 0,7794 |
| Test F1 | 0,8548 |
| Test average precision (AP) | 0,8997 |
| Test ROC AUC | 0,9759 |
| Test karışıklık matrisi | TN=1.929, FP=3, FN=15, TP=53 |

Bu test kümesinde 2.000 kaydın 68’i arızadır. Aynı kayıtlı test bölmesinde Random Forest için F1 de 0,8548’dir; ancak çapraz doğrulama F1’i Gradient Boosting model seçim ölçütüdür. Önceki kaynak notebook tablosundaki CV F1 değeri 0,8331, ayrıca proje brief’inde verilen CV referansı 0,835643’tür. Güncel sonuç 0,833135’tir; `outputs/reference_comparison.csv` bu farkı kaydeder, değiştirmez veya açıklanmış gibi göstermez. Yeniden çalıştırma sürümlere ve çalıştırma koşullarına bağlı olarak farklı sonuç üretebilir; raporlayacağınız sayıları o çalıştırmanın çıktı dosyalarından alın.

## `outputs/` dosyaları

Çıktı klasörü mevcut değilse komut satırı çalışması tarafından oluşturulur. Başlıca dosyalar:

- `model_comparison.csv`, `best_parameters.json`, `tuning_summary.csv`, `tuning_top_candidates.csv` ve `search_logs/`: model karşılaştırması, bulunan ayarlar ve arama kayıtları.
- `controlled_experiments.csv`, `ordered_holdout.json`: özellik/örnekleme ablation’ı ve satır sırasına duyarlılık deneyi.
- `data_quality.json`, `split_summary.json`, `validation_summary.json`, `run_metadata.json`: kaynak verisi, bölme, sızıntı kontrolleri ve çalıştırma bilgileri.
- `confidence_intervals.json`, `product_type_metrics.csv`, `error_analysis_cases.csv`: sabit test kümesi bootstrap aralıkları, ürün tipi alt grupları ve hata örnekleri.
- `permutation_importance*.csv`, `shap_importance*.csv`, `shap_metadata.json`: açıklanabilirlik tabloları ve örnekleme bilgileri.
- `figures/`: sınıf dağılımı, özellik dağılımları, korelasyon, model karşılaştırması, ROC/PR, karışıklık matrisleri, deneyler, hata ve ürün tipi analizleri ile SHAP ve permütasyon önem grafikleri. PNG’ler 300 DPI olarak kaydedilir.
- `figure_captions.json`: grafik başlıkları, hangi veriden üretildikleri ve rapor bölümü bilgileri.
- `reference_baseline/`: önceki kaynak notebook ve kullanıcı referans değerlerinin karşılaştırma kayıtları.

Grafik dosyaları analiz sonuçlarını görselleştirir; notebook bu dosyaları `outputs/figures/` altından görüntüler. Sonuçların yeniden üretimi için hem komut satırı çalışmasını hem de notebook’un okuduğu aynı proje klasörünü kullanın.

## Modeller ve değerlendirme yaklaşımı

`models.py` tarafından kurulan ve `training.py` içinde aranan model aileleri Logistic Regression, Decision Tree, Random Forest, Gradient Boosting ve KNN’dir. Hiperparametre aramaları `GridSearchCV` ile pozitif sınıf F1’ini eniyiler; sınıf dengeleme seçeneği olarak `RandomOverSampler` da aranır. Her modelin en iyi adayı 0,5 eşikle ayrılmış test kümesinde değerlendirilir.

Raporlanan ölçütler accuracy, balanced accuracy, precision, recall, F1, average precision, ROC AUC ve TN/FP/FN/TP değerleridir. Ayrıca CV ve eğitim F1’i, bootstrap aralıkları, ürün tipi alt grupları, hata incelemesi, özellik mühendisliği/örnekleme ablation’ı ve sabit sıralı holdout karşılaştırması üretilir. Rastgele eğitim/test bölmesi ana değerlendirmedir; ilk 8.000 ve son 2.000 satıra dayalı sıralı holdout yalnızca satır sırası duyarlılığı için ek bir kontroldür.

Permütasyon önemi test verisinde F1 düşüşünü ölçer. SHAP, eğitim CV’sinde seçilen modeli ve kaynakla karşılaştırma için Random Forest’ı inceler; mevcut çıktılarda bunlar Gradient Boosting ve Random Forest’tır. Her iki model için aynı stratified 300 test kaydı ve eğitim bölümünden 100 kayıtlık background kullanılır. SHAP ve önem puanları model davranışını açıklar; nedensellik göstermez ve otomatik özellik seçimi yapmaz.

## Bilinen sınırlılıklar

- Veri kümesi sentetiktir ve arızalar azınlık sınıfıdır; test ve CV sonuçları başka fabrika, makine veya gerçek saha için garanti değildir.
- Aynı 5 katlı CV, hiperparametre adaylarını puanlamak ve en iyisini seçmek için kullanılır. Bu nedenle seçilmiş CV skoru iyimser olabilir. Eğitim/test holdout’u ayrı tutulmuştur; daha tarafsız bir iç tahmin için nested CV değerlendirilebilir.
- Veri satırlarının sırası ile bazı sensörlerde güçlü ardışık ilişki vardır. Sıralı holdout gerçek zaman serisi tahmini değildir; kaynakta zaman damgası ya da geleceğe dönük deployment ayrımı belirlenmemiştir.
- Eşik 0,5 ve seçim ölçütü F1 olarak sabittir. Yanlış alarm ve kaçırılan arızanın operasyonel maliyetleri verilmediğinden maliyet odaklı eşik seçimi yapılmamıştır.
- Bootstrap aralıkları sabit test kayıtlarını yeniden örnekler; yeni saha, yeni sensör veya modeli yeniden eğitme belirsizliğini kapsamaz.
- Arıza modu sütunları ile hedef arasındaki 27 uyuşmazlık çözülmez; `Machine failure` kaynak hedefi olarak kalır.
- Ablation varyantları seçilmiş model ailesi ve ayarlarıyla karşılaştırılır, her varyant için ayrı hiperparametre araması yapılmaz.


## Atıf

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C). Veri kümesi sayfası CC BY 4.0 lisansını belirtir; kullanım ve dağıtımda UCI’nin atıf koşullarını izleyin.
