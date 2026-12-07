# Google Drive Yerleşimi

Ana klasör: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

```text
PhysioLoad_AI_Project/
├── code/
├── data/
│   ├── archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
│   ├── metadata/v1/
│   ├── interim/v1/                 statik kareler ve referanslar
│   ├── processed/v1/
│   └── splits/v1/
├── users/berk-can/
│   ├── models/{checkpoints,calibrators}/v1/
│   └── outputs/{predictions,metrics,figures,reports,logs,reference_review}/v1/
└── references/
```

`PHYSIOLOAD_PROCESSED_VERSION=v1` varsayılandır. Her veri ve çıktı kategorisinin altında aynı sürüm klasörü kullanılır; `data` altında yalnız metadata, interim, processed ve splits bulunur. Ham arşiv sürümü v2 değişmez; Colab'da arşivler runtime diskinde `/content/physioload-data/data/raw/v2/<dataset>` altında çıkarılır. Human3.6M erişim sağlanana kadar kullanılmaz. Lisanslı arşivler ve inceleme görselleri Git'e eklenmez. Sürüm veya protokol değişirse her kategoride yeni sürüm dizini açılır.
