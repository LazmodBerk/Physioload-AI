# VS Code ile Colab Üzerinde PhysioLoad Eğitimi

Google Colab, Python ve Jupyter uzantıları bu bilgisayarda kurulu durumdadır.
VS Code'da `google.colab` uzantısı kullanılacaktır.

## Yerleşim

```text
Yerel VS Code                  Colab runtime                 Google Drive
notebooks/*.ipynb  -------->  /content/physioload-ai  <---- PhysioLoad_AI_Project
proje kodu                     GPU / geçici disk             data/<kategori>/design_final + users/berk-can/
```

## İlk bağlantı

1. Bu klasörü VS Code ile açın.
2. `notebooks/00_environment_check.ipynb` dosyasını açın.
3. Sağ üstte kernel seçiciyi açıp Colab çalışma zamanını seçin.
4. Google hesabıyla oturum açın ve gerekiyorsa GPU runtime seçin.
5. İlk hücreyi çalıştırın; Drive bağlama isteğini onaylayın.

İlk hücre Colab'da eksikse `mediapipe`, `rtmlib` ve `onnxruntime`
bağımlılıklarını sabitlenmiş sürümleriyle otomatik kurar. Kurulu paketler sonraki
çalıştırmalarda yeniden indirilmez. Git checkout'u güncellendikten sonra eski
`physioload` modülleri kernel belleğinden çıkarılıp yeniden yüklenir; yeni kodu
görmek için normalde kernel'i elle yeniden başlatmak gerekmez.

İlk hücre, varsayılan olarak
`https://github.com/LazmodBerk/Physioload-AI.git` deposunun `develop` dalını
`/content/physioload-ai` altına sığ klonlar. Checkout zaten varsa
seçilen dal `FETCH_HEAD` olarak alınır; yalnız geçici runtime kod kopyası bu
commit'e eşitlenip izlenmeyen runtime dosyaları temizlenir. Kalıcı veri ve
çıktılar Drive altında olduğundan bu işlem onlara dokunmaz. Farklı bir depo veya
dal gerektiğinde `PHYSIOLOAD_REPO_URL` ve `PHYSIOLOAD_REPO_BRANCH` değişkenleri
kullanılabilir.

Varsayılan kalıcı kök
`/content/drive/MyDrive/PhysioLoad_AI_Project` dizinidir. Farklı bir klasör adı
kullanılacaksa ilk hücreden önce `PHYSIOLOAD_DRIVE_PROJECT` ortam değişkenini
ayarlayın. Drive bağlanamaz veya yazılamazsa notebook geçici diske düşmek yerine
açık hata ile durur.

## Günlük kullanım

Notebook'ları aktif numara sırasıyla çalıştırın. Paylaşılan veri fiziksel `data/<kategori>/design_final`, kişisel model ve sonuçlar `users/berk-can/` altındaki kategori/`design_final` dizinlerine yazılır. Bilimsel mantıksal sürüm `v1_design_extended` olarak kalır. Runtime kopsa bile Drive çıktıları kalır.

`01` notebooku varsayılan olarak paylaşılan Drive klasörü
`1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh` içindeki lisanslı arşivlere Colab hesabıyla
erişir. Dosya adı ve boyutu doğrulandıktan sonra TAR'lar yerel runtime'a
`rsync --partial` ile kopyalanır ve güvenli biçimde
`/content/physioload-data/data/raw/v2` altında açılır. Sonraki notebooklar Drive
mount üzerinden değil, bu yerel açılmış
veriden çalışır. Farklı bir klasör için `PHYSIOLOAD_DRIVE_ARCHIVE_FOLDER_URL`,
önceden bağlı yerel bir arşiv dizini için `PHYSIOLOAD_DATASET_ARCHIVE_ROOT`
kullanılabilir.

Eğitimden önce şunları doğrulayın:

- `context` satırı `colab (vscode)` veya `colab`
- `device` satırı GPU isteniyorsa `cuda`
- `artifacts root` PhysioLoad Drive klasörü
- `processed ver` doğru veri sürümü

## GitHub kaynağı

Varsayılan HTTPS deposu herkese açık olduğu için Colab'da kimlik bilgisi
gerekmez. Depo özel yapılırsa `PHYSIOLOAD_REPO_URL` için erişim yöntemi Colab
Secrets üzerinden kurulmalıdır; erişim anahtarı notebook'a veya Git'e yazılmaz.


## Terminal biçiminde ilerleme

Notebooklarda beyaz widget kutuları yerine ASCII metin çubukları kullanılır. Sonuç tabloları IPython display ile önceki Jupyter/Pandas biçiminde gösterilir. `rsync` arşiv aktarımının canlı çıktısı notebook stdout'una yönlendirilir; SHA-256 ve TAR çıkarma ayrı ilerleme gösterir. Toplamı önceden bilinmeyen taramalarda yalnız tamamlanan iş sayısı ve hız gösterilir.

 02 çalışmasını kullanma
1. Ham v2 runtime cache erişilebilir olmalı (gerekiyorsa 01'i çalıştır).
2. Mevcut `data/interim/design_final/static_frames.csv` ve `validated_reference_landmarks.csv` varsa 02'nin yalnız ortam ve son kanıtlı ön doğrulama hücresini çalıştır.
3. `users/berk-can/outputs/figures/design_final/reference_review/anatomical_lr_r3/frame_evidence_queue.csv` ve `frame_evidence/*.jpg` incelenir. Her JPG sol tarafta RGB, sağda referans overlay. JSON şablonları kare anahtarına özgüdür; reviewer, method, review_path, review_sha256, gerçek açıklama ve ilgili doğrulama alanları doldurulmadan kayıt sayılmaz. Kamera görünümü ve düzlem bilgisi ham RGB/kamera metadatasına dayanmalı, referans koordinatları karar girdisi olmamalı. Semantik duruş etiketleri gerçek duruşlara dayanır. Onaylanamayan kayıtları false bırak.
4. Şablonların kopyalarını kullanabilir veya doğrudan doldurabilirsin; PHYSIOLOAD_CAMERA_VIEW_MAP ve PHYSIOLOAD_POSE_LABEL_MAP ile yolları ver. Yeniden yalnız son hücreyi çalıştır. Fit3D dahil doğrulanmış adayların seçilen referans koordinatları yeniden üretilir; başarılı ve başarısız kayıtlar ayrı CSV olur. Review limit daha fazla aday gerekirse artırılır. 150 hedefi + önceden belirlenen 50 rezerv hata değerlerine bakılmadan seçilir.
5. prevalidation_coverage.csv hedef karşılanmışsa 03–08 çalıştır. Model başarısızlıkları gizlenmez; 08 en az üç ortak açı ve geçerli kapsamı yeniden kontrol eder. 02 ağır tarama yeniden gerektiğinde imzalı çoklu tablo checkpoint'i kullanılır; önceki tarama sonuçlarını silme. Onaysız statik eşikler fixed_pilot kalır; pilot bağımsız test değildir.
6. 08 G1–G10 tasarım/teknik/deney kanıtı ayrımını, H1–H6 ve AS/HP raporlarını üretir. Sentetik test gerçek biyomekanik doğruluk değildir. Ana deney için geliştirmede gerekçeli statik ve kalite protokolü kilidi gerekir; final bağımsız test ancak bu koşullarda raporlanır.


### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.

### MPI alt uzuv düzeltmesi ve hızlı pilot yenileme (anatomical_lr_r3)

MPI TRAIN 28 anatomik sol kalça/diz/ayak bileği 18/19/20, sağ 23/24/25. Fit3D r2 eşlemesi korunur. r2 tasarım modu için tam 02 tekrarına gerek yok: güncel 02a ilk kod hücresi (bootstrap) ve ardından `refresh_pilot_references` hücresi. Statik adayların kimlikleri korunur; r2 referans CSV'leri `_history/reference_mapping/fit3d_lr_r2` altında yedeklenir. MPI etiketleri değiştirilir, yeni MPI RGB/overlay kanıtları üretilir; aynı hash'e sahip Fit3D görselleri kopyalanabilir. Eski onaylar aktarılmaz. Ham v2 önbelleği eksikse 01 ile geri yükleyin. Ana çalışma için tam 02 gerekir. Yeni `anatomical_lr_r3` klasöründe inceleme yapılır. 150 ana + 50 rezerv ayrı CSV ve referans dosyalarında tutulur; `prevalidation_selection.csv` yalnız ana seti içerir, `prevalidation_reserve.csv` ve `prevalidation_reserve_reference_landmarks.csv` rezervdir. `target_met` iki veri seti, kapsama ve rezerv koşullarını gerektirir. Yeni MPI görsellerinde anatomik eşleme yeniden görsel kontrol edilmelidir.
