# 02a — Manuel referans doğrulama

02'nin oluşturduğu mevcut kare inceleme kuyruğunu kullanın. 00–02'yi yeniden çalıştırmayın. 02a bir yardımcı notebooktur; 9 ana notebook değişmez ve otomatik zincir bu manuel adımı atlayamaz: 03 hedef karşılanmadığında durur.

1. Colab'da güncel `notebooks/02a_reference_validation.ipynb` dosyasını açın. Ortam hücresini, sonra panel hücresini çalıştırın. Google Drive'ın aynı proje köküne bağlandığını kontrol edin.
2. İnceleyen adını yazın. Sol orijinal RGB ile sağ referans overlay'i karşılaştırın. Noktalar anatomik yerlere oturmuyorsa hizalama "hayır"; örtülme, belirsizlik veya yanlış eklem eşleşmesini uygun saymayın. Dosya adı tek başına duruş kanıtı değildir.
3. Duruş ve kamera görünümü etiketini görüntüye göre seçin. "Diğer/belirsiz" hedefe sayılmaz. 2B düzlem uygunluğu yalnız görüntü düzlemindeki geometrik ölçümleri anlatır; 3B veya metrik ölçek onayı değildir. Sağ-sol karşılaştırması için iki tarafın görülebilir ve karşılaştırılabilir olması gerekir. Sapma derecesi için gerekçeli ölçüm veya kalibrasyon kanıtı yoksa boş bırakın; sayısal B özelliği yoksa A2/A3 kapsamı azalabilir. Kamera görünümü etiketi, kendi başına derece kanıtı değildir.
4. Gerçek kareye özgü gözlem yazıp "Kaydet ve ilerle"ye basın. Karar Drive'daki `manual_review_journal.json` dosyasına atomik kaydedilir. Panel yeniden açıldığında ilk incelenmemiş kareye gider; önceki kararlar düzenlenebilir. Aynı anda tek panel kullanın. Kaydetmeden sonraki kareye geçmek karar üretmez.
5. En az 150 uygun inceleme adayı, 5 kişi, 3 tanımlı duruş, 2 görünüm hedeflenir. Mümkünse rezerv için 200 uygun aday inceleyin. Panel sayısı yalnız ön inceleme sayısıdır.
6. 02a son hücresini çalıştırın. Referans projeksiyonlarının ham v2 runtime dosyaları mevcut olmalı; yoksa önce 01 ile aynı ham yolu geri getirin. 02'nin uzun taraması tekrarlanmaz. Son hücre reviewed JSON haritalarını oluşturup mevcut 02 CSV'leri üzerinden seçimi üretir. 02 son hücresinin yeniden çalıştırılması gerekmez. Sonuç `target_met=True` değilse 03'e geçmeyin; gerekirse daha fazla aday inceleyin.
7. 03–08'i sırayla çalıştırın. 08 gerçek ortak eklem göstergelerini, A0–A4 kapsamını ve bilimsel hedefleri yeniden kontrol eder.

Kayıtlar: `users/berk-can/outputs/figures/v1/reference_review/fit3d_lr_r2/` altındaki journal ve reviewed JSON dosyaları; `data/processed/v1/prevalidation_selection.csv` ve `prevalidation_reference_landmarks.csv`; `users/berk-can/outputs/metrics/v1/prevalidation_coverage.csv`. Ham görseller ve inceleme kanıtları Git'e eklenmez.

Mevcut 300 görsel yetersiz kalırsa, 02'nin yalnız son ön doğrulama hücresinden önce `os.environ["PHYSIOLOAD_REVIEW_LIMIT"]="500"` ile aday limitini artırabilirsiniz. 02a panelini yeniden açın; kuyruk genişlemesi aynı kare kimliklerine ait kararları korur. Statik taramayı yeniden çalıştırmayın.

### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.
