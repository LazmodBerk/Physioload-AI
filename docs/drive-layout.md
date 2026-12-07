# Google Drive Yerleşimi

Ana klasör: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

```text
PhysioLoad_AI_Project/
├── code/
├── data/
│   ├── archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
│   └── v1/
│       ├── metadata/
│       ├── interim/                 statik kareler, referans, poz checkpoint
│       ├── processed/
│       ├── splits/
│       ├── models/{checkpoints,calibrators}/
│       ├── outputs/{predictions,metrics,figures,reports,logs}/
│       └── reference_review/        özel inceleme görselleri
└── references/
```

`PHYSIOLOAD_PROCESSED_VERSION=v1` varsayılandır. Tüm deney çıktıları aynı sürüm kökünde kalıcıdır; önceki sürümler ve eski users dizinleri silinmez veya taşınmaz. Ham arşiv sürümü v2 değişmez; Colab'da arşivler runtime diskinde `/content/physioload-data/data/raw/v2/<dataset>` altında çıkarılır. Human3.6M erişim sağlanana kadar kullanılmaz. Lisanslı arşivler ve inceleme görselleri Git'e eklenmez. Sürüm veya protokol değişirse yeni bir sürüm dizini açın.
