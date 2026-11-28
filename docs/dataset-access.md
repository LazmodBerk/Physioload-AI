# Veri Seti Erişimi ve Yerleşimi

Fit3D, Human3.6M ve MPI-INF-3DHP lisanslı veri setleridir. Bu depo veri dosyalarını indirmez,
yeniden dağıtmaz veya Drive'a otomatik kopyalamaz. Erişim başvurusu, lisans ve
kullanım koşulları araştırmacı tarafından resmi kaynaklardan tamamlanmalıdır.

## Beklenen yerleşim

```text
data/archives/fit3d.tar.gz
data/archives/human36m.tar.gz
data/archives/mpi_inf_3dhp.tar.gz
data/metadata/dataset_inventory.csv
```

MPI-INF-3DHP verisi yalnızca [resmî proje sayfasındaki](https://vcai.mpi-inf.mpg.de/3dhp-dataset/)
erişim ve kullanım koşulları kabul edilerek edinilmelidir.

Envanterde `MPI-INF-3DHP`, `mpi_inf_3dhp` veya `3dhp` yazılabilir; kod bunları
tek bir `MPI-INF-3DHP` etiketine dönüştürür. Ham dosya dizini her durumda
yerel cache'te `data/raw/mpi_inf_3dhp/` olarak kalır.

Drive'daki desteklenen kanonik arsiv adlari `fit3d.tar[.gz]`,
`human36m.tar[.gz]` ve `mpi_inf_3dhp.tar[.gz]` seklindedir. Istenirse arsivin
yanina tam SHA-256 degerini iceren `<arsiv-adi>.sha256` dosyasi konabilir.
Notebook arsivi Drive uzerinde acmaz; once yerel cache'e kopyalar, checksum'i
dogrular ve path traversal veya link iceren guvensiz arsivleri reddeder.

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

