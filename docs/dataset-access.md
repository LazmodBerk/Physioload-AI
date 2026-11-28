# Veri Seti Erişimi ve Yerleşimi

Fit3D, Human3.6M ve MPI-INF-3DHP lisanslı veri setleridir. Bu depo veri dosyalarını indirmez,
yeniden dağıtmaz veya Drive'a otomatik kopyalamaz. Erişim başvurusu, lisans ve
kullanım koşulları araştırmacı tarafından resmi kaynaklardan tamamlanmalıdır.

## Beklenen yerleşim

```text
data/raw/fit3d/
data/raw/human36m/
data/raw/mpi_inf_3dhp/
data/raw/other/
data/metadata/dataset_inventory.csv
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

İşlenmiş veriler yeni ön işleme mantığında yeni bir sürüme yazılmalıdır.
Mevcut `manifest.json` ile parametreler uyuşmazsa üzerine yazma yapılmaz.

## Gizlilik

- Lisansın izin vermediği görüntüler depoya, rapora veya herkese açık bağlantıya
  eklenmez.
- Kişi kimlikleri gerekiyorsa takma kimlikle kaydedilir.
- Yalnızca türetilmiş metrikler ve paylaşılması izinli örnekler raporlanır.

