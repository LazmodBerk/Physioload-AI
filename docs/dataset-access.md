# Veri Seti Erişimi ve Yerleşimi

Fit3D ve MPI-INF-3DHP lisanslı veri setleridir. Human3.6M erişimi henüz
onaylanmadığından aktif deney kapsamına dahil değildir. Bu depo veri dosyalarını indirmez,
yeniden dağıtmaz veya Drive'a otomatik kopyalamaz. Erişim başvurusu, lisans ve
kullanım koşulları araştırmacı tarafından resmi kaynaklardan tamamlanmalıdır.

## Beklenen yerleşim

```text
data/raw/fit3d/
data/raw/mpi_inf_3dhp/
data/archives/fit3d.tar.gz
data/archives/mpi_inf_3dhp.tar
data/raw/other/
data/metadata/design_final/dataset_inventory.csv
```

MPI-INF-3DHP verisi yalnızca [resmî proje sayfasındaki](https://vcai.mpi-inf.mpg.de/3dhp-dataset/)
erişim ve kullanım koşulları kabul edilerek edinilmelidir.

Envanterde `MPI-INF-3DHP`, `mpi_inf_3dhp` veya `3dhp` yazılabilir; kod bunları
tek bir `MPI-INF-3DHP` etiketine dönüştürür. Ham dosya dizini her durumda
`data/raw/mpi_inf_3dhp/` olarak kalır.

`dataset_inventory.csv` için önerilen sütunlar:

```text
image_id,dataset,subject_id,trial_id,camera_id,image_path,pose_label,reference_path,view_label,frame_index
```

Arşivler Drive klasörü `1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh` içinde tutulur.
`01` notebooku Colab'ın bağlı Drive ağacında bu klasörü bulur; beklenen iki
dosyanın adı ve tam boyutu uyuşmadan kopyalama veya çıkarma başlamaz. TAR'lar
`rsync --partial` ile `/content/physioload-data/archives` altındaki geçici
runtime diskine kopyalanır, SHA-256 ile kaydedilir ve ham veri yerel runtime
diskinde çıkarılır.
İşleme Drive mount üzerinden yapılmaz. Başarılı çıkarma sonrasında geçici TAR'lar
varsayılan olarak silinir. Yerel çalışma kopyaları Git'e veya herkese açık
çıktılara eklenmez; runtime sıfırlanınca yeniden hazırlanır.

İşlenmiş veri v1 altında korunur; değişen deney girdileri yeni deney kimliğine yazılır.
Mevcut `manifest.json` ile parametreler uyuşmazsa üzerine yazma yapılmaz.

## Gizlilik

- Lisansın izin vermediği görüntüler depoya, rapora veya herkese açık bağlantıya
  eklenmez.
- Kişi kimlikleri gerekiyorsa takma kimlikle kaydedilir.
- Yalnızca türetilmiş metrikler ve paylaşılması izinli örnekler raporlanır.

