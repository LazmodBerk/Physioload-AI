# Google Drive Yerleşimi

Ana klasör: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

```text
PhysioLoad_AI_Project/
├── code/
│   └── physioload-source.zip
├── data/
│   ├── archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
│   ├── raw/{fit3d,mpi_inf_3dhp,other}/
│   ├── metadata/
│   ├── interim/static_frames/
│   ├── processed/v2_split844_research_audit/
│   └── splits/v2_split844_research_audit/
├── references/
└── users/berk-can/
    ├── models/{checkpoints,calibrators}/
    └── outputs/{predictions,metrics,figures,reports,logs}/
```

`code/physioload-source.zip`, özel GitHub deposu hazır olana kadar Colab için
çalışır kaynak paketidir. Git deposu bağlandığında notebook bootstrap'ı repo
URL'sini tercih eder; veri ve deney çıktıları Drive'da kalmaya devam eder.

Human3.6M erişim izni alınana kadar aktif veri ağacında bulunmaz. Paylaşılan
arşiv klasörü Colab'ın oturum açmış hesabıyla klasör kimliği üzerinden okunur;
alternatif olarak `PHYSIOLOAD_DATASET_ARCHIVE_ROOT` arşivlerin bulunduğu bağlı
bir dizini gösterebilir. Arşivler çalışma öncesinde yerel runtime diskine
`rsync --partial` ile kopyalanır ve
`/content/physioload-data/data/raw/<version>/<dataset>` altında çıkarılır. Drive'da
ham çıkarılmış kopya oluşturulmaz; yalnız arşiv ve türetilmiş deney çıktıları
kalıcıdır.

