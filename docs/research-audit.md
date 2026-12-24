# Tasarım dönemi ve v1 veri sözleşmesi

Fit3D ve MPI-INF-3DHP aktif, Human3.6M erişim izni alınamadığı için bu deneyin kapsamı dışında; OpenCap yalnız yöntemsel kaynak. Ham sürüm v2. Kişi bölümü 8/4/4. Teknik ön deneme 30/5/3; bu dönemki bilimsel pilot 150 doğrulanmış RGB–referans görüntüsü, 5 kişi, 3 semantik duruş, 2 görünüm ve 3 ortak referanslı eklem göstergesi. 1000/10 ana deney ikinci döneme aittir.

Aktif fiziksel veri kategorileri `PhysioLoad_AI_Project/data/{metadata,interim,processed,splits}/design_final`; modeller ve kullanıcı sonuçları ilgili `design_final` klasörlerindedir. Kayıtlı deney `four_model_pilot`, inceleme kanıtları `outputs/figures/design_final/reference_review/anatomical_lr_r3/` altındadır. Mantıksal sürüm ve deney kimlikleri manifestlerde korunur.

## Önceki 02 çalışmasını kullanma
1. Ham v2 runtime cache erişilebilir olmalı (gerekiyorsa 01'i çalıştır).
2. Mevcut `data/interim/design_final/static_frames.csv` ve `validated_reference_landmarks.csv` varsa 02'nin yalnız ortam ve son kanıtlı ön doğrulama hücresini çalıştır.
3. `users/berk-can/outputs/figures/design_final/reference_review/anatomical_lr_r3/frame_evidence_queue.csv` ve `frame_evidence/*.jpg` incelenir. Her JPG sol tarafta RGB, sağda referans overlay. JSON şablonları kare anahtarına özgüdür; reviewer, method, review_path, review_sha256, gerçek açıklama ve ilgili doğrulama alanları doldurulmadan kayıt sayılmaz. Kamera görünümü ve düzlem bilgisi ham RGB/kamera metadatasına dayanmalı, referans koordinatları karar girdisi olmamalı. Semantik duruş etiketleri gerçek duruşlara dayanır. Onaylanamayan kayıtları false bırak.
4. Şablonların kopyalarını kullanabilir veya doğrudan doldurabilirsin; PHYSIOLOAD_CAMERA_VIEW_MAP ve PHYSIOLOAD_POSE_LABEL_MAP ile yolları ver. Yeniden yalnız son hücreyi çalıştır. Fit3D dahil doğrulanmış adayların seçilen referans koordinatları yeniden üretilir; başarılı ve başarısız kayıtlar ayrı CSV olur. Review limit daha fazla aday gerekirse artırılır. 150 hedefi + önceden belirlenen 50 rezerv hata değerlerine bakılmadan seçilir.
5. prevalidation_coverage.csv hedef karşılanmışsa 03–08 çalıştır. Model başarısızlıkları gizlenmez; 08 en az üç ortak açı ve geçerli kapsamı yeniden kontrol eder. 02 ağır tarama yeniden gerektiğinde imzalı çoklu tablo checkpoint'i kullanılır; önceki tarama sonuçlarını silme. Onaysız statik eşikler fixed_pilot kalır; pilot bağımsız test değildir.
6. 08 G1–G10 tasarım/teknik/deney kanıtı ayrımını, H1–H6 ve AS/HP raporlarını üretir. Sentetik test gerçek biyomekanik doğruluk değildir. Ana deney için geliştirmede gerekçeli statik ve kalite protokolü kilidi gerekir; final bağımsız test ancak bu koşullarda raporlanır.

İlerleme terminal ASCII, sonuç tabloları Jupyter/Pandas. Lisanslı görüntüler ve kanıt dosyaları Git'e eklenmez. 

Statik tarama checkpoint ve geçmişi `data/interim/design_final/` altında; poz çıkarım checkpoint'leri `users/berk-can/models/checkpoints/design_final/four_model_pilot/pose_checkpoint/` altında. Eski mutlak `review_path` değerleri hashlenmiş girdiler değiştirilmeden merkezi çözümleyiciyle ele alınır. Ham arşiv ve runtime v2 cache değişmez.

### Manuel inceleme paneli

02a yardımcı notebooku, mevcut inceleme görsellerini kullanarak kare bazında kararları Drive'da saklar. Ön doğrulamayı son hücresinden oluşturur; uzun 02 taraması tekrarlanmaz. [Kullanım ve sınırlamalar](reference-review.md).

### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.

### MPI alt uzuv düzeltmesi ve hızlı pilot yenileme (anatomical_lr_r3)

MPI TRAIN 28 anatomik sol kalça/diz/ayak bileği 18/19/20, sağ 23/24/25. Fit3D r2 eşlemesi korunur. r2 tasarım modu için tam 02 tekrarına gerek yok: güncel 02a ilk kod hücresi (bootstrap) ve ardından `refresh_pilot_references` hücresi. Statik adayların kimlikleri korunur; r2 referans CSV'leri `_history/reference_mapping/fit3d_lr_r2` altında yedeklenir. MPI etiketleri değiştirilir, yeni MPI RGB/overlay kanıtları üretilir; aynı hash'e sahip Fit3D görselleri kopyalanabilir. Eski onaylar aktarılmaz. Ham v2 önbelleği eksikse 01 ile geri yükleyin. Ana çalışma için tam 02 gerekir. Yeni `anatomical_lr_r3` klasöründe inceleme yapılır. 150 ana + 50 rezerv ayrı CSV ve referans dosyalarında tutulur; `prevalidation_selection.csv` yalnız ana seti içerir, `prevalidation_reserve.csv` ve `prevalidation_reserve_reference_landmarks.csv` rezervdir. `target_met` iki veri seti, kapsama ve rezerv koşullarını gerektirir. Yeni MPI görsellerinde anatomik eşleme yeniden görsel kontrol edilmelidir.
