# WiFiLocate AI — 3 dakikalık demo senaryosu

**0:00–0:20 | Tanıtım:** “WiFiLocate AI, yedi WiFi sinyalinin RSSI değerlerinden UCI ölçüm ortamındaki dört odadan birini tahmin eder.”

**0:20–0:40 | Veri:** “Kullandığımız UCI Wireless Indoor Localization veri setinde yedi RSSI özelliği ve dört oda etiketi bulunuyor. Bu model yalnızca bu ölçüm ortamına özeldir.”

**0:40–1:15 | İlk tahmin:** “Örnek Veriler bölümünden test kümesindeki gerçek bir Oda 1 ölçümünü seçiyorum. Tahmin düğmesi yedi girdiyi doldurur. Olasılıkları oda başına ve grafikte görüyoruz; bunlar kesin doğruluk garantisi değildir.”

**1:15–1:40 | İkinci oda:** “Şimdi test verisinden Oda 3 örneğini seçip gerçek sınıf ile model sonucunu karşılaştırıyorum. Modelin hata yapabileceği de bu karşılaştırmayla görülebilir.”

**1:40–2:00 | Hatalı giriş:** “Bir alanı boş bıraktığımda uygulama hangi WiFi alanının eksik olduğunu söylüyor. Geçersiz pozitif veya aralık dışı RSSI değerleri tahmine gönderilmez.”

**2:00–2:35 | Performans:** “Performans sekmesinde eğitim CV Macro F1 ortalaması en yüksek olan Random Forest seçilmiş. Eğitim kümesinde CV Macro F1 değeri 0,9863; ayrı 400 örnekli test kümesinde Accuracy 0,9800 ve Macro F1 0,9801. SVM testte 0,9875 doğruluk gösterse de model seçiminde test kümesi kullanılmadı. Confusion matrix'te oda bazındaki sonuçları da görebiliyoruz.”

**2:35–2:50 | Sonuç:** “Bu çalışma WiFi fingerprinting yaklaşımını gösterir. Başka binalarda kullanım için o ortamdan yeni ölçümlerle modelin yeniden eğitilmesi gerekir.”

*Bu metin, bölümler arasında kısa geçişlerle yaklaşık 2 dakika 50 saniyede okunacak şekilde hazırlanmıştır.*
