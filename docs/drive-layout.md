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

Kalıcı veri kategorileri `PhysioLoad_AI_Project/data/{metadata,interim,processed,splits}/v1`; modeller `users/berk-can/models/{checkpoints,calibrators}/v1`; kullanıcı sonuçları `users/berk-can/outputs/{predictions,metrics,figures,reports,logs}/v1`. İnceleme görselleri ve kanıt JSON'ları `outputs/figures/v1/reference_review/` altında. 03–08 aynı giriş içerik özetiyle `engineering_prevalidation_<id>` veya `main_<id>` altına yazılır. Eski `data/v1` düzeni varsa isteğe bağlı `scripts/migrate_v1_layout.py` aracı önce kuru çalışma, sonra `--apply` ile kopyalar; kaynaklar silinmez, çakışmaların üzerine yazılmaz. Boş Drive'da taşıma gerekmez.

Ham arşivler Drive'da kalır; çıkarılmış ham veriler Colab runtime diskinde v2 altında kullanılır. 00–02 ortak envanter ve inceleme verisini, 03–08 deney kimlikli sonuçları kaydeder. İnceleme görselleri ve kanıtlar lisanslı özel veri olarak Git'e eklenmez. Yerel geliştirmede, ayrı Drive artefakt kökü yoksa models ve outputs repo kökünde aynı kategori/v1 düzenini kullanır.

Ayrıntılar: [araştırma uyumu](research-audit.md).
