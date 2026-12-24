# PhysioLoad AI — Mühendislik Tasarımı demonstrasyonu

Tek RGB kare, MediaPipe Heavy ve mevcut dokuz geometrik gösterge:
dört diz/dirsek açısı, gövde ve sol kaval yönelimi, koşullu diz asimetrisi,
yaklaşık antropometrik X/Y (piksel). Dış kuvvet, moment kolu ve dış moment
ayrı gösterilir fakat doğrulanmış yük/ölçek yoksa HESAPLANAMAZ.
Klinik değerlendirme, gerçek 3B CoM, CoP veya GRF değildir.

## macOS'ta tek tıkla açma

Depo kökündeki `PhysioLoad_AI.command` dosyasının bir kopyası Masaüstü'nde
durur ve çift tıklanır. Dosya `~/Desktop/BİTİRME PROJESİ/physioload-ai`
klasörüne geçer, gerekirse `.venv` ortamını ve paketleri kurar, demoyu
http://localhost:8501 adresinde açar. Klasördeki etkin Git sürümü çalışır;
bu nedenle sunumdan önce `git log -1 --oneline` ile sürümü kontrol edin.
İlk açılışta Terminal e-posta sorarsa boş bırakıp Enter'a basın.
Port 8501 doluysa önceki Terminal penceresini kapatın.

## Yerel çalışma (depo kökünde)

```bash
python -m pip install -e .
python -m pip install -r demo/requirements.txt
python demo/app.py --self-test
python demo/camera_view_pilot.py
python -m streamlit run demo/app.py --server.address 127.0.0.1
```

Varsayılan koyu tema depo kökündeki .streamlit/config.toml dosyasından yüklenir.
Tarayıcı: http://localhost:8501. Modeli hazırla, kamera izni ver, sabit pozda kare yakala.
Fotoğraf yedeği de var. İlk model ağırlığı indirmesi internet gerektirebilir.
Sürekli video analizi yapılmaz; görüntü diske kaydedilmez.
Yeni kare için kamera aracının temizleme düğmesini kullan.

## Ölçüm ve risk

Mevcut physioload.pose, landmarks, geometry ve risk_profiles modülleri kullanılır.
04–07 notebooklarındaki 9 geometrik gösterge, minimum segment uzunluğu
(0,002 köşegen), üç deterministik bozunum düzeyi, risk bileşenleri ve karar
kuralları uyarlanmıştır. Açılar ve 2B merkez yalnız kabul durumunda
gösterilir; iki merkez bileşeninin de kabulü işaret için gereklidir.
Yönelimler x sağa, y aşağı koordinat konvansiyonundadır.
Diz asimetrisi için operatörün bu kareye özgü bağımsız RGB incelemesi ve
gerekçe kaydı gereklidir; bu klinik veya otomatik düzlem doğrulaması değildir.
Koşul sağlanmıyorsa sonuç yoktur. Diğer ölçümlerin kararını etkilemez.

Eşikler: demo/pilot_thresholds.json, genişletilmiş dört modelli tasarım
pilotunun MediaPipe eşikleri (engineering_prevalidation_da9b41bb475921df, 50bf63d).
Kaynak: 06 threshold_lock/manifest.json; SHA256 snapshot içinde kayıtlı.
Tam hassasiyetli 18 profil: 6 validation_pilot, 12 fixed_pilot (0,50).
Asimetri ve antropometrik X/Y için sabit pilot eşikler, bağımsız doğrulama yok.
C,V,G,U değerleri, B eksikliği, kullanılan profil, eşik türü ve gerekçe
ayrı görünür. 24 Aralık 2026'daki 150 kareye tamamlama deneyinde
(engineering_prevalidation_1776d6dbd262a2e5) doğrulama kareleri değişmedi ve
validation_pilot eşikleri aynı kaldı. B mevcut değilse sıfır kabul edilmez. Risk kalibre hata
olasılığı değildir. Nihai eşik onayı veya bağımsız test yoktur.

İlk genişletilmiş deneyin 150 seçilmiş ana karesindeki kayıtlı MediaPipe koordinatları
üzerinden demo formülleri bağımsız olarak yeniden hesaplandığında 1350/1350
geometrik adayın kabul/ret/hesaplanamaz durumları notebook 07 ile eşleşti.
Bu kayıtlı koordinat denetimidir, yeni MediaPipe çıkarımı veya klinik test değildir.

Antropometrik X/Y'de üst gövde, 0,678 kütle payı ve orta nokta (0,50) ile
temsil edilir. Bu basitleştirilmiş varsayımdır; Winter (2009) HAT merkez oranı
kalçadan omuza 0,626'dır. Açı sonuçları bu katsayıdan etkilenmez.

## Duruş önerisi (deneysel)

17 Aralık 2026'da eklenen panel, sabit geometrik kurallarla duruş önerir.
Eğitilmiş sınıflandırıcı değildir, doğruluğu ölçülmemiştir ve Kalite Kapısı
kararına veya kayıtlı deney sonuçlarına girmez.

## B ön deneyi — ayrı notebook

Yeni Colab CPU runtime: 00_environment_check → 01_dataset_inventory →
06a_camera_view_risk_pilot. Aynı runtime'da 00/01 zaten tamamlandıysa
doğrudan 06a. 02/02a/03/03a/04–08 yeniden çalıştırılmaz.
Mevcut 150 doğrulanmış ana kare ve varsa doğrulanmış, aynı kişi bölümlerindeki
rezervler kullanılır. Çıktı: outputs/camera_view_pilot/ altındaki ZIP.
Fit3D/MPI referans 3B ve MediaPipe world tahmininden yerel eklem düzlemi
sapması ayrı hesaplanır. Referans B yalnız değerlendirmedir; tahmine girmez.
Neredeyse doğrusal üçlülerde B hesaplanamaz. B'li ve B'siz sıralamalar
aynı havuzda karşılaştırılır, eski eşikler B'li profile uygulanmaz.
Yan/çapraz doğrulanmış görüntü yoksa notebook bunu açıkça kaydeder.
Bu ön deneyin sonucu alınmadan B demo kararına eklenmez.

## Dönem sınırı

Danışman onaylı 14 haftalık plan: tasarım ve ön doğrulama.
Yük/CoP tahmini, ana deney, bağımsız test, nihai eşik kalibrasyonu, model
geliştirme, postür yorumlama, çoklu kare, gelişim takibi ve nihai ürün
bitirme kapsamındadır. Gerçek fiziksel büyüklükler ancak gerekli bağımsız
girdiler ve referanslarla değerlendirilebilir; yoksa sınırlılık kaydı gerekir.
Eski deneyler ve notebooklar değiştirilmez.

## Prova

Tam vücut sabit kare; kollar yukarı yeni kare; eksik/örtülü alt uzuv kare.
Karar sonuçları gerçek tahmine bağlıdır, belirli kabul veya ret garanti edilmez.
Sentetik self-test geometri ve karar kurallarını kontrol eder; gerçek kamera
ve notebook çalıştırması ayrıca gereklidir.
