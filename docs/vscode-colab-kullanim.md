# VS Code ile Colab Üzerinde PhysioLoad Eğitimi

Google Colab, Python ve Jupyter uzantıları bu bilgisayarda kurulu durumdadır.
VS Code'da `google.colab` uzantısı kullanılacaktır.

## Yerleşim

```text
Yerel VS Code                  Colab runtime                 Google Drive
notebooks/*.ipynb  -------->  /content/physioload-ai  <---- PhysioLoad_AI_Project
proje kodu                     GPU / geçici disk             data/*/v1 + users/berk-can/*/v1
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

Notebook'ları numara sırasıyla çalıştırın. Veri ve ayrımlar `data/{metadata,interim,processed,splits}/v1/`; checkpoint, inceleme görselleri ve çıktılar `users/berk-can/` altında saklanır. Runtime kopsa bile Drive çıktıları kalır. Yeni sürüm önceki dizinleri silmez. 02 ve diğer uzun döngülerde ilerleme/ETA gösterilir.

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
