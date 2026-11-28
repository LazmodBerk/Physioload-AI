# Google Drive Yerleşimi

Ana klasör: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

```text
PhysioLoad_AI_Project/
├── code/
│   └── physioload-source.zip
├── data/
│   ├── archives/{fit3d,human36m,mpi_inf_3dhp}.tar[.gz]
│   ├── archives/*.tar[.gz].sha256          # istege bagli checksum
│   ├── raw/                                # eski/dogrudan yerlesim (opsiyonel)
│   ├── metadata/
│   ├── interim/static_frames/
│   ├── processed/v1/
│   └── splits/v1/
├── references/
└── users/berk-can/
    ├── models/{checkpoints,calibrators}/
    └── outputs/{predictions,metrics,figures,reports,logs}/
```

`code/physioload-source.zip`, özel GitHub deposu hazır olana kadar Colab için
çalışır kaynak paketidir. Git deposu bağlandığında notebook bootstrap'ı repo
URL'sini tercih eder; veri ve deney çıktıları Drive'da kalmaya devam eder.

Notebook'lar kanonik adli dataset arsivlerini once yerel cache'e kopyalar,
SHA-256 degerini dogrular ve guvenli bicimde acar. Colab varsayilan cache'i
`/content/physioload-data`, yerel varsayilan cache ise
`~/.cache/physioload` dizinidir. Metadata, split ve deney ciktilari Drive'da
kalir; yalnizca lisansli ham dataset dosyalari calisma diskine acilir.

