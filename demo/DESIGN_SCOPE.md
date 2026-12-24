# Tasarım kapsamı ve kapanış kanıtı

Kaynak: danışman onaylı 30.10.2026 Mühendislik Tasarımı Proje Planı (G3–G10,
10–12 / 13–14. haftalar) ve Bitirme Tasarım Ayrımı (14+14 hafta).
Eski ayrımda sağ–sol yük/CoP tahmini geçse de ayrıntılı onaylı plan gerçek
GRF, kuvvet paylaşımı ve CoP'nin tek RGB'den ölçüldüğü iddiasını dışlar.
Uygun fiziksel referans ve danışman onayı olmadan bu kapsam genişletilmez.

## Tasarımda
- 150 pilot kare, 4 poz modeli; önceki deney arşivleri korunur.
- Dokuz 2B gösterge ve koşullu mekanik girdilerin geçersizlik durumu.
- Kalite Kapısı tasarımı; güncel genişletilmiş deneyden 18 kayıtlı MediaPipe pilot eşik profili.
- B matematiksel tanım, sentetik kontroller ve ayrı keşifsel 06a notebook.
- Tek kare demo, ölçüm bazlı açıklanabilir karar; kayıt/klinik yorum yok.

## Bitirmede
15–17: veri işleme/ana örneklem ve uygulama altyapısı.
18–21: model geliştirme, uygun fiziksel veri bulunursa koşullu yük/CoP
araştırması; tek RGB'den doğrulanmamış gerçek kuvvet iddiası yok.
22–24: gelişmiş eklem yükü koşulları, B tahmininin değerlendirilmesi,
nihai risk profili, postür yorumlama ve Quality Gate uygulaması.
25–26: bağımsız kişi temelli test, eşikler test öncesinde dondurulur,
hata ve performans karşılaştırması.
27–28: bütünleşik prototip, rapor, sunum.
Bu önerilen ayrıntılandırma danışman onayının yerine geçmez.

## Tarihsel v1 kayıtlı verilerle demo uyum denetimi
Ana arşiv: engineering_prevalidation_30682ec36a02a51f (8b32461).
Ek arşiv: extended_model_benchmark_53c8b4477adb3544.
- 150 MediaPipe kare × 9 geometrik gösterge = 1350 aday.
- Arşivlenmiş ortak noktalar kullanılarak, GitHub blob kimliği doğrulanan
  demo ölçüm çekirdeğinin izole ortamda yeniden hesabı: 1257/1257
  hesaplanabilir karar ve 93/93 hesaplanamaz durum eşleşti.
  Azami risk farkı 2.6672e-13. Eşitlik sınırında 1e-12 mutlak sayısal
  tolerans kullanıldı; eşikler değiştirilmedi.
- Bu izole kontrol, depodan okunan geometri/risk fonksiyonlarının ilgili
  alt kümesi ve önceden eşlenmiş nokta CSV'leriyle yapıldı; tam kurulu
  uygulama, kamera, MediaPipe çıkarımı veya tüm pytest sonucu değildir.
- B aday fonksiyonu: Git blob kimliği doğrulanmış kodun 7 sentetik kontrolü geçti.
- Önceki ana arşivde 3600/3600 B alanı eksik; gerçek B notebook sonucu
  henüz üretilmedi. 06a çalışmadan yan/çapraz gerçek doğrulama iddiası yok.
- Plan G8: referans tahmin girdisi değildir. 06a'daki referans B yalnız
  değerlendirme ve ideal koşul kıyasıdır. Eski eşikler yeni B profiline aktarılmaz.
- Planın ilk A1 tanımı koşullu zamansal süzmedir; gerçek pilotun A1'i
  mevcut görünürlük bileşenidir. Zamansal karşılaştırma yapılmadı.
  Protokol farkı ve veri kaynağı değişikliği danışmanla belgelenmelidir.

Son yerel adımlar: demo/app.py --self-test, demo/camera_view_pilot.py,
python -m pytest -q, kamera provası ve 06a gerçek veri çalıştırması.

## 06a gerçek görüntü ön deneyi — tamamlanan kayıtlı sonuç denetimi
Deney: camera_view_pilot_6bb012329e44a885; commit c091a45.
200 kare (150 ana + 50 rezerv), 800 açı adayı, 516 eşleşen B, 412 ortak
ana risk ölçümü. Ön/arka görüntüler; yan/çapraz yok. Arşiv CRC, 28 özet
ve 36 eşit kapsama satırı yeniden hesaplanarak doğrulandı. Ham görüntüden
çıkarım yeniden çalıştırılmadı. %50 pilot MAE: B yok 4,703403°;
tahmini B 6,487330°; referans B 6,738806°. Validation: 4,492928°,
5,524620°, 5,717915°. Eşit ağırlıklı B adayı kullanılmaz; eski eşikler
ve karar algoritması korunur. Bu, B'nin her koşulda yararsızlığını
kanıtlamaz. Bağımsız test ve yeni kalibrasyon bitirme dönemindedir.
Yerel kamera testi ve güncel tam pytest sonucu henüz doğrulanmadı.


## Genişletilmiş tasarım (15 Aralık 2026) — güncel demo
Deney: engineering_prevalidation_da9b41bb475921df; kaynak 50bf63d.
150 ana + 50 rezerv; 12 kişi, 5 duruş, 5 görünüm. 30 denetim / 28 uyum.
Dört modelin ortak değerlendirilebilir kare sayısı 148; 08 ön doğrulama
150 değerlendirilebilir kare hedefi false. Bu eksiklik saklanmaz; danışman
kapsam kararı veya önceden tanımlı rezerv protokolü gerekir.
06 eşikleri onaylı nihai eşik değildir. Demo 6 validation_pilot ve 12
fixed_pilot MediaPipe profilini kullanır; B kullanılmaz. Arşivlenen
koordinatlarla formüllerin bağımsız yeniden hesabında 1350/1350 karar
aynı, azami risk farkı 9.53e-14 ve kabul edilen değer farkı 3.13e-12.
Bu tam pytest, yeni kamera çıkarımı veya bağımsız test değildir.
Eşik manifesti SHA256: 52b0f8f9aa5b4380d7e83b2d5acf0d9fb3db851e4a65542653d11d8630c406a3.

## 150 kareye tamamlama (24 Aralık 2026)
Deney: v1_design_extended_reserve150 /
engineering_prevalidation_1776d6dbd262a2e5; kaynak 50bf63d; notebook 09.
İlk deneyde MediaPipe'ın başarısız olduğu 2 kare (2/150), çıkarımdan önce
kaydedilen sırayla rezervden tamamlandı. Seçimde hata, referans ve risk
kullanılmadı. Dört modelin ortak kare sayısı 150; 08 ön doğrulama hedefi true.
G3 ve G8 "kanıt mevcut"; G4 asimetri örneği olmadığı için eksik.
%50 kapsamda A0 → A3 açı MAE: MediaPipe 6,632 → 4,324° (%34,80);
RTMPose-S 5,613 → 4,649° (%17,17); ViTPose-B 5,739 → 4,121° (%28,19);
HRNet-W32 5,723 → 4,654° (%18,67). İlk 148 karede azalma sırasıyla
%35,46, %16,41, %27,96 ve %18,45 idi.
7.200 karar: 3.965 kabul, 833 ret, 2.402 hesaplanamaz.
Tekrarlanabilirlik: 14 eski kare yeniden çalıştırıldı. MediaPipe ve ViTPose-B
pratikte aynı; RTMPose-S 3, HRNet-W32 1 karede 1° açı farkı sınırını aştı
(en çok 1,49° ve 2,59°). Sınır yükseltilmedi; devam kararı bu sonuç
görüldükten sonra verildi. 148 karenin kayıtlı tahminleri aynen kullanıldı.
Bağımsız test değildir.

## Sunum demosu
Sunumda depo kökündeki `PhysioLoad_AI.command` ile güncel `main` demosu açılır.
v1.0.0-design etiketinden sonra eklenen duruş önerisi paneli deneyseldir,
doğruluğu ölçülmemiştir ve Kalite Kapısı kararına girmez. Pilot eşikler
etiketli sürümle aynıdır.
