# PhysioLoad AI — Mühendislik tasarımı (1–14. hafta)

Bu belge tasarım dönemi literatür/benchmark ve yöntem seçimi kaydıdır. Ana deney veya yeni model eğitimi değildir. Veri kaynakları **Fit3D ve MPI-INF-3DHP** olarak kalır; hiçbir yeni veri seti indirilmez veya split değiştirilmez.

## Kaynak ve model seçimi

| Kaynak | Referans ve uygunluk | Sınırlama / karar |
|---|---|---|
| Fit3D | Kalibre RGB görünümleri, Vicon 3B iskelet, egzersiz ve tekrar bilgisi. Resmî dağıtım sayfası TRAIN için 8, TEST için 3 kişi bildirir. | Tüm yayımlanmış kişi sayısı yerel arşivdeki kişi sayısı değildir. Statik aralık ve anatomik hizalama ayrıca incelenir. Kullanımda. |
| MPI-INF-3DHP | Çok kameralı markerless yakalama; duruş, görünüm ve örtülme çeşitliliği. | Kalibrasyon/2B-3B izdüşümü, RGB senkronizasyonu ve sol-sağ eşleme doğrulanmalı. Kullanımda. |
| OpenCap | İki veya daha fazla telefon ile 3B kinematik ve dinamik kestirim; yöntemsel karşılaştırma. | Tek RGB ve bağımsız kuvvet ölçümü ile aynı protokol değildir. Yeni veri kaynağı olarak eklenmedi. |
| MediaPipe Pose Landmarker Heavy | Tek görüntü modu, 33 landmark, presence ve visibility. | Model güveni gerçek hata olasılığı değildir. Ortak 2B anatomik noktalarla kıyaslanır. |
| RTMPose (rtmlib Body lightweight) | Gerçek zamanlı 2B poz kestirimi; COCO ortak noktaları. | Ayrı visibility bilgisi yok; bilinmeyen özellik uydurulmaz. Model/detektör birlikte zamanlanabilir; model-zoo FPS ile yerel süre doğrudan karşılaştırılmaz. |

Kaynaklar (9 Aralık 2026):
- Fit3D resmî dağıtım açıklaması: https://fit3d.imar.ro/fit3d
- Mehta vd., 3DV 2017: https://vcai.mpi-inf.mpg.de/3dhp-dataset/
- Uhlrich vd., OpenCap, 2023: https://doi.org/10.1371/journal.pcbi.1011462
- MediaPipe: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- Jiang vd., RTMPose, 2023: https://arxiv.org/abs/2303.07399
- rtmlib: https://github.com/Tau-J/rtmlib

Yayımlanan COCO AP, 3B MPJPE/PCK, FPS ve bu projenin görüntü düzlemi açı MAE ölçütleri farklıdır; sayılarını doğrudan aynı başarı sıralamasına sokmuyoruz. 03'te iki model aynı 150 RGB kare, aynı referanslar, ortak anatomik sözlük ve aynı hesaplama ortamında değerlendirilir. Model seçimi validation kişi-makro MAE ile gerekçelendirilir; ikinci model sonuçları da saklanır. Yerel benzersiz kişi, duruş, kamera, okunabilirlik ve kullanım kaydı 01–02a çıktılarından alınır. 150 ana + 50 rezerv seçim korunur; yeni erişim talebi veya 1000 kare toplama bu dönem görevi değildir.

## 7–9. hafta: fiziksel model tasarımı ve tanımlanabilirlik

- Statik 2B eklem açısı: iki segment arasındaki açı; yönelimler görüntü düzlemine göre; asimetri yalnız karşılaştırılabilir iki diz zincirinde mutlak açı farkı. Antropometrik ağırlıklı 2B konum gerçek CoM veya CoP değildir.
- İki düşey destek ve yalnız bilinen ağırlık altında statik denge için, destekler x_L ve x_R, toplam ağırlık W ve kuvvet bileşkesinin etkime konumu x ise: F_L + F_R = W; F_R = W*(x-x_L)/(x_R-x_L); F_L = W-F_R. Bu yalnız ideal, eş düzlemli, statik iki destek varsayımının analitik modelidir. x bilinmiyorsa kuvvet dağılımı tanımlanamaz. 2B tahmini konum tek başına x değildir.
- CoP: temas kuvvetlerinin ve momentlerinin bileşke etkime noktasıdır. Temas/kuvvet bilgisi ve kalibre destek düzlemi olmadan gerçek CoP verilmez. İdeal örnek için x_CoP=(F_L*x_L+F_R*x_R)/(F_L+F_R); bağımsız referans şarttır.
- Dış moment: bilinen kütle, yerçekimi, kuvvet hattı, geçerli düzlem ve metrik ölçek altında F=mg, M=F*d_perp. Bu toplam eklem momenti, kas kuvveti ya da gerçek eklem yükü değildir.
- Güncel araştırma önerisinin sınırına göre yük dağılımı/CoP **ölçüm çıktısı değildir**; burada yalnız eski dönem planındaki tasarım başlığını fizibilite açısından karşılamak üzere açıklanmıştır. 04/05/07 koşullu mekanik fonksiyonları analitik/sentetik olarak sınar. Gerçek kuvvet veya CoP doğrulaması yapılmış sayılmaz.

## 10–14. hafta: teknik fizibilite

C,V,B,G,U özelliklerinin kökeni bağımsızdır; B'nin gerçek sayısal kanıtı yoksa azaltılmış profil kullanılır. Sentetik B kontrolleri gerçek kamera ölçümü değildir. Mevcut validation eşikleri pilot eşiklerdir; danışman onayı uydurulmaz. A0–A3 aynı havuzda eşit kabul sayısı ile, A4 kararları ayrı raporlanır. Train/validation alt analizleri, kişi-makro hata ve kabul edilen kişi sayısı, yönelim/asimetri ek analizleri, başarısız bozunumlar, negatif sonuçlar ve eşitlikler dahil edilir.

Ham CSV tam hassasiyetle kalır. Sunum tablolarında açı, süre ve diğer sıradan metrikler 3 ondalık, risk/eşik 4, normalize büyüklükler 6 ondalık gösterilir; küçük sıfır dışı değer bilimsel gösterimle korunur. Deney kökeni ve dosya hash kayıtları 08'de üretilir.

## Çalıştırma

Yeni kernel; aynı Drive kökü ve v1 işlenmiş veri, ham v2. PHYSIOLOAD_STUDY_MODE=engineering_design. Mevcut 00 ortamı ve 01/02/02a kanıtları kullanılabilir. 00 kontrol; 01 sadece ham veri yoksa; 02 ve 02a mevcut geçerli seçim ve hash doğrulanmış inceleme varsa yeniden çalıştırılmaz. 03–08 tamamını sırayla çalıştır. Yeni tasarım deney kimliği eski pilotu silmez. 08 raporunda semester_design_scope.csv, formatted_tables/index.csv ve experiment_provenance.json kontrol edilir. Ana deney, bağımsız test, nihai eşik kilidi, model geliştirme/eğitim ve final prototipi 15–28. haftalara bırakılır.

## Genişletilmiş ayrı pilot (isteğe bağlı)

Bkz. [v1_design_extended çalışma kılavuzu](extended-design.md). Eski v1 sonuçları değişmez.
