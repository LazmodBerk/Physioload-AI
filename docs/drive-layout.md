# Google Drive yerleşimi

Mevcut proje klasörü: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4).

```text
PhysioLoad_AI_Project/
  code/
  data/
    archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
    raw/                         mevcut ham veri kategorileri
    metadata/v1/
    interim/v1/                  statik adaylar, referanslar, tarama checkpoint
    processed/v1/                ön doğrulama kümesi
    splits/v1/                   kişi temelli ayrım
  references/
  users/berk-can/
    models/
      calibrators/v1/
      checkpoints/v1/<experiment_id>/pose_checkpoint/
    outputs/
      figures/v1/reference_review/
      logs/v1/
      metrics/v1/
      predictions/v1/
      reports/v1/
```

Kalıcı veri kategorileri `PhysioLoad_AI_Project/data/{metadata,interim,processed,splits}/v1`; modeller `users/berk-can/models/{checkpoints,calibrators}/v1`; kullanıcı sonuçları `users/berk-can/outputs/{predictions,metrics,figures,reports,logs}/v1`. İnceleme görselleri ve kanıt JSON'ları `outputs/figures/v1/reference_review/anatomical_lr_r3/` altında. 03–08 aynı giriş içerik özetiyle `engineering_prevalidation_<id>` veya `main_<id>` altına yazılır. Eski `data/v1` düzeni varsa isteğe bağlı `scripts/migrate_v1_layout.py` aracı önce kuru çalışma, sonra `--apply` ile kopyalar; kaynaklar silinmez, çakışmaların üzerine yazılmaz. Boş Drive'da taşıma gerekmez.

Ham arşivler Drive'da kalır; çıkarılmış ham veriler Colab runtime diskinde v2 altında kullanılır. 00–02 ortak envanter ve inceleme verisini, 03–08 deney kimlikli sonuçları kaydeder. İnceleme görselleri ve kanıtlar lisanslı özel veri olarak Git'e eklenmez. Yerel geliştirmede, ayrı Drive artefakt kökü yoksa models ve outputs repo kökünde aynı kategori/v1 düzenini kullanır.

Ayrıntılar: [araştırma uyumu](research-audit.md).

### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.

### MPI alt uzuv düzeltmesi ve hızlı pilot yenileme (anatomical_lr_r3)

MPI TRAIN 28 anatomik sol kalça/diz/ayak bileği 18/19/20, sağ 23/24/25. Fit3D r2 eşlemesi korunur. r2 tasarım modu için tam 02 tekrarına gerek yok: güncel 02a ilk kod hücresi (bootstrap) ve ardından `refresh_pilot_references` hücresi. Statik adayların kimlikleri korunur; r2 referans CSV'leri `_history/reference_mapping/fit3d_lr_r2` altında yedeklenir. MPI etiketleri değiştirilir, yeni MPI RGB/overlay kanıtları üretilir; aynı hash'e sahip Fit3D görselleri kopyalanabilir. Eski onaylar aktarılmaz. Ham v2 önbelleği eksikse 01 ile geri yükleyin. Ana çalışma için tam 02 gerekir. Yeni `anatomical_lr_r3` klasöründe inceleme yapılır. 150 ana + 50 rezerv ayrı CSV ve referans dosyalarında tutulur; `prevalidation_selection.csv` yalnız ana seti içerir, `prevalidation_reserve.csv` ve `prevalidation_reserve_reference_landmarks.csv` rezervdir. `target_met` iki veri seti, kapsama ve rezerv koşullarını gerektirir. Yeni MPI görsellerinde anatomik eşleme yeniden görsel kontrol edilmelidir.
