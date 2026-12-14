# 02a — Otomatik yönelim ve referans doğrulama

02'nin oluşturduğu statik kareleri kullanın; 00–02'yi yeniden çalıştırmanız
gerekmez. 02a'nın önerilen hücresi elle etiketleme olmadan kalibre 3B
referans/kamera geometrisinden 0–180° gövde yönelimi ve duruş önerisi
çıkarır. MediaPipe, aynı RGB karedeki ortak kritik noktalarla izdüşümü
karşılaştırır. Sınıra yakın veya tutarsız kareler kabul edilmez.

1. Colab'da güncel `notebooks/02a_reference_validation.ipynb` dosyasını açın. Ortam hücresini ve sonra otomatik seçim hücresini çalıştırın. Yalnız eski r2 referanslarınız varsa yenileme hücresinden önce `os.environ["PHYSIOLOAD_REFRESH_REFERENCES"]="1"` ayarlayın.
2. Çıktıdaki `prevalidation_coverage.csv` için `target_met=True` arayın. Sonuç `automatic_view_labels.csv` içinde açı, sınıf, bin merkezinden sapma, normalize RMSE, güven, durum ve eleme nedeni ile saklanır.
3. Hedef eksikse `PHYSIOLOAD_AUTO_LABEL_LIMIT` değerini artırıp aynı hücreyi yeniden çalıştırın. Sonuca bakarak RMSE/güven veya 5° sınır marjını gevşetmeyin.
4. Hedef yine dolmazsa isteğe bağlı manuel panel geri dönüş olarak kullanılabilir; normal otomatik akışta tek tek etiketleme gerekmez.
5. `target_met=True` sonrası 03–08'i sırayla çalıştırın. 08 gerçek ortak eklem göstergelerini, A0–A4 kapsamını ve bilimsel hedefleri yeniden kontrol eder.

Kayıtlar: `data/processed/v1/prevalidation_selection.csv`, `prevalidation_reserve.csv` ve iki referans landmark dosyası; `users/berk-can/outputs/metrics/v1/automatic_view_labels.csv` ile `prevalidation_coverage.csv`. Ham görseller Git'e eklenmez.

Varsayılan 600 otomatik aday yetersiz kalırsa otomatik hücreden önce
`os.environ["PHYSIOLOAD_AUTO_LABEL_LIMIT"]="1000"` kullanabilirsiniz. Tarama
imzalı checkpoint ile aynı kareleri tekrar işlemez; statik 02 taramasını
yeniden çalıştırmayın.

### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.

### MPI alt uzuv düzeltmesi ve hızlı pilot yenileme (anatomical_lr_r3)

MPI TRAIN 28 anatomik sol kalça/diz/ayak bileği 18/19/20, sağ 23/24/25. Fit3D r2 eşlemesi korunur. r2 tasarım modu için tam 02 tekrarına gerek yok: güncel 02a ilk kod hücresi (bootstrap) ve ardından `refresh_pilot_references` hücresi. Statik adayların kimlikleri korunur; r2 referans CSV'leri `_history/reference_mapping/fit3d_lr_r2` altında yedeklenir. MPI etiketleri değiştirilir, yeni MPI RGB/overlay kanıtları üretilir; aynı hash'e sahip Fit3D görselleri kopyalanabilir. Eski onaylar aktarılmaz. Ham v2 önbelleği eksikse 01 ile geri yükleyin. Ana çalışma için tam 02 gerekir. Yeni `anatomical_lr_r3` klasöründe inceleme yapılır. 150 ana + 50 rezerv ayrı CSV ve referans dosyalarında tutulur; `prevalidation_selection.csv` yalnız ana seti içerir, `prevalidation_reserve.csv` ve `prevalidation_reserve_reference_landmarks.csv` rezervdir. `target_met` iki veri seti, kapsama ve rezerv koşullarını gerektirir. Yeni MPI görsellerinde anatomik eşleme yeniden görsel kontrol edilmelidir.
