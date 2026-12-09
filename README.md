# WiFiLocate AI

**WiFi Sinyal Gücünden Makine Öğrenmesi ile Kapalı Alan Konum Tespiti** — Büşra Arslan, 23181616041, Gazi Üniversitesi Teknoloji Fakültesi Bilgisayar Mühendisliği.

## Proje amacı

UCI iç mekân ölçüm ortamındaki yedi RSSI sinyalini kullanarak dört oda sınıfından birini tahmin eden, Streamlit tabanlı yerel bir demo uygulamasıdır. WiFi fingerprinting, erişim noktalarından alınan sinyal örüntülerini etiketli konum örüntüleriyle eşleştirir.

## Veri seti ve lisans

[UCI Wireless Indoor Localization, ID 422](https://archive.ics.uci.edu/dataset/422/wireless+indoor+localization), CC BY 4.0. Kaynak atfı: UCI Machine Learning Repository, Wireless Indoor Localization. Beklenen veri şeması 2000 satır, yedi RSSI sütunu (`wifi_1`…`wifi_7`) ve `room` hedefidir. Yerel `results/dataset_summary.json` indirilen sürümün gerçek boyutunu ve lisans metaverisini kaydeder.

## Teknolojiler ve model mimarisi

Python 3.12, pandas, scikit-learn, Streamlit, matplotlib, seaborn, Joblib. Random Forest, ölçeklenmiş SVM ve ölçeklenmiş KNN; stratified %80/%20 holdout ve eğitim bölmesinde 5-fold CV kullanır. Seçim CV Macro F1'a göre yapılır. Test kümesi hiperparametre aramasında kullanılmaz. Özdeş RSSI vektörlerinin kopyaları ayıklanıp tekilleştirilir. SVM olasılık tahmini sağlar; olasılıklar kesinlik garantisi değildir.

## Kurulum (PowerShell)

```powershell
Set-Location C:\WiFi-Indoor-Localization
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Veri indirme ve model eğitimi

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe train.py
```

UCI erişimi başarısızsa sahte veri üretilmez. `models/best_model.joblib`, `models/model_metadata.json` ve ölçüm sonuçları gerçek eğitim tamamlanınca oluşturulur.

## Uygulama

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Yerel adres normalde `http://localhost:8501` olur. Girişler `-120 ≤ RSSI < 0 dBm` aralığında doğrulanır ve eğitimdeki her özellik aralığı gösterilir. Eğitim aralığının dışındaki fiziksel olarak geçerli değerlerde uyarı verilir. Kat planı 2×2 kutulu, yalnızca temsili bir çizimdir. En yüksek sınıf olasılığı %60'ın altındaysa arayüz sezgisel bir düşük güven uyarısı gösterir; bu eşik kalibre edilmiş istatistiksel bir sınır değildir. Anlık sınıf olasılığı test kümesinin genel doğruluk skorundan ayrı gösterilir.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Performans

UCI dosyası **2.000 × 8** boyutunda doğrulandı; eksik hücre ve özdeş RSSI fingerprint bulunmadı. Veri, stratified olarak 1.600 eğitim ve 400 test örneğine ayrıldı. Seçim yalnızca eğitim kümesindeki 5-fold CV Macro F1 ortalamasına göre yapıldı. Test kümesi model veya hiperparametre seçimi için kullanılmadı.

| Model | CV Macro F1 (ortalama ± std) | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9863 ± 0.0051 | 0.9800 | 0.9806 | 0.9800 | 0.9801 |
| SVM | 0.9826 ± 0.0105 | 0.9875 | 0.9879 | 0.9875 | 0.9875 |
| KNN | 0.9856 ± 0.0032 | 0.9850 | 0.9852 | 0.9850 | 0.9850 |

**Seçilen model: Random Forest.** Eğitim CV Macro F1 ortalaması 0.9863 ile en yüksek olduğu için seçilmiştir; testte SVM daha yüksek skor alsa da test sonuçları seçimde kullanılmamıştır. En iyi RF ayarı 150 ağaçtır. Bunlar yalnızca bu ayrılmış test kümesindeki sonuçlardır; başka ortamlara genellenebilirliği garanti etmez. Ayrıntılar `results/metrics.json`, `results/model_comparison.csv` ve `results/classification_report.csv` dosyalarındadır.

`pytest` doğrulaması: **24 test geçti** (veri, girdi sınırları, %60 arayüz sezgisel eşiği, model/metadata, Streamlit AppTest ve deployment dosyaları dahil).

## Proje yapısı

`app.py` arayüz; `train.py` eğitim akışı; `src/` yükleme, doğrulama, eğitim ve tahmin modülleri; `scripts/` veri ve rapor komutları; `data/` yerel veri; `models/` model; `results/` ölçüm çıktıları; `reports/` rapor ve demo metnidir.

## Sınırlılıklar

Model sadece UCI veri toplama ortamındaki erişim noktaları ve cihaz koşulları için geçerlidir. Başka binalarda ek veri toplamadan genellenebilir olduğu varsayılmaz. RSSI çevre, cihaz ve yönelimle değişebilir. Olasılık kalibrasyonu kesin fiziksel güven ölçüsü değildir.

## Canlı demo ve GitHub

Uygulama Streamlit Community Cloud üzerinde yayımlandı. [WiFiLocate AI canlı demosunu](https://wifilocate-ai.streamlit.app) açabilir, kaynak kodunu [GitHub proje deposunda](https://github.com/arslan44busra-png/WiFi-Indoor-Localization) inceleyebilirsiniz.

Deployment bağımlılıkları `requirements.txt` dosyasında; model, metadata ve sonuç görselleri repodaki `models/` ve `results/` klasörlerindedir.

## Geliştirici

Büşra Arslan · 23181616041 · Gazi Üniversitesi, Teknoloji Fakültesi, Bilgisayar Mühendisliği.
