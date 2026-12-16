# Genişletilmiş mühendislik tasarımı — v1_design_extended

`v1_design_extended` bilimsel kimliktir. Drive'daki fiziksel sürüm klasörü
`design_final`, kayıtlı pilot klasörü `four_model_pilot` ve dört modelli çıkarım
klasörü `four_model_inference` olarak çözülür. Manifestlerdeki eski kimlikler ve
SHA256 değerleri değiştirilmez; bkz. [final storage layout](final-storage-layout.md).

Eski v1 deneyleri, 03a ve 06a pilotları korunur. Bu çalışma ayrı bir keşifsel pilot; bağımsız test değildir. B risk hesabı kapalıdır. Sonuçların iyileşmesi zorunlu değildir.

Her notebookun ilk kod hücresinden önce çalıştırın (kernel değişirse tekrarlayın):

```python
import os
os.environ["PHYSIOLOAD_PROCESSED_VERSION"]="v1_design_extended"
os.environ["PHYSIOLOAD_RAW_VERSION"]="v2"
os.environ["PHYSIOLOAD_STUDY_MODE"]="engineering_design"
os.environ["PHYSIOLOAD_REVIEW_LIMIT"]="1200"
os.environ["PHYSIOLOAD_JOBS_PER_DATASET_SPLIT"]="300"
os.environ["PHYSIOLOAD_MAX_STATIC_FRAMES_PER_JOB"]="32"
```

Aynı Drive kökü ve kullanıcıyı kullanın. 00 → 01 → 02 → 02c_extended_design_review → 03b_extended_design_benchmark → 04 → 05 → 06 → 07 → 08. 02c, 02a yerine; 03b, 03 ve 03a yerine çalışır. 06a v1 pilotudur, yeniden çalıştırmayın. Yeni notebookları 02c/03b dışındaki her aşamada sürüm ayarını kontrol ederek çalıştırın. 00b danışman onayı olmadan ana deney kilidi üretmek için kullanılmaz.

02 yeni ve daha geniş statik aday taraması yapar. 02c referans 3B torso yönü ve duruş geometrisini önerir; manuel hizalama, görünürlük, düzlem ve duruş onayı olmadan seçim yapılmaz. Referans açısı B değildir. İnceleme kuyruğu 1200 adayla başlar; eksik sınıflar için PHYSIOLOAD_REVIEW_LIMIT artırıp 02c ilk seçim hücresini yeniden çalıştırın. 150 ana + 50 rezerv ve pilot asgari kapsamı sağlanmalı. Duruş hedefi 40/40/35/35 (ayakta/kollar yukarı/oturma/çömelme), beş görünüm için 30'ar kare. Gerçek uygun veri yetersizse yeniden dağıtım ve shortfall raporlanır. En az 3 validation kişisi ve önceki pilot kapsamı zorunlu; 5 görünüm ve 4 hedef duruş yoksa bunun sunumda açıkça belirtilmesi gerekir. Dengesiz örneklem seçimini kabul etmeden önce mümkünse daha fazla aday inceleyin. Yeni seçim eski veri üzerine yazılmaz. 02c'de son hücreyle seçimden sonra bağımsız geometri panelini kullanın; sonra son hücreyi tekrar çalıştırın. B kapalı; sapma alanlarına tahmini derece yazmayın.

03b aynı 150 karede dört model çalıştırır, 04–08 için ortak landmark dosyasını üretir. COCO modellerinde olmayan noktalar doldurulmaz. 04–08 genel ölçüm, duyarlılık, A0–A4 kararları ve eşit kapsam/ablation analizlerini dört model için üretir. 08 ortak referanslı açılarda dört modelin tamamını arar. Tüm deney boyunca aynı Git commit kullanılmalı. Eski pilot sonuçlarıyla yeni sonuçlar ayrı kohort olarak karşılaştırılır, doğrudan nedensel iyileşme iddia edilmez.

Kontrol: prevalidation_coverage.csv, extended_design_main_balance.csv, extended_design_reserve_balance.csv, pose_benchmark.csv, reference_angle_benchmark.csv, risk_coverage_curves.csv, A0–A4 karar tabloları, ablation ve kişi-makro çıktıları, experiment_provenance.json. 03b hata veren modelleri raporlar; tüm karelerde başarısız bir modelle tamamlanmış deney sayılmaz.

Ham veriler, insan onayları ve model ağırlıkları olmadan gerçek sonuçlar doğrulanmış sayılamaz. Yeni v1_design_extended sonuçları teze ayrı pilot olarak eklenmelidir. Eski v1 korunur.

08 ayrıca `extended_design_vs_v1.csv` ve `extended_design_comparison_status.json` üretir. Eski `engineering_prevalidation_30682ec36a02a51f` arşiv metrik dosyası yerinde değilse `PHYSIOLOAD_V1_COMPARISON_RUN` ile doğru eski deney kimliğini belirtin. Eski CSV yoksa yalnız yeni sonuç yazılır ve eksik arşiv belirtilir; eski değer uydurulmaz. Eski ana deney iki model içerir; eski 03a dört modelli ek raporu ayrı karşılaştırma kaynağıdır.

02c panelinde referans yönü (0–180°) ve hesaplama kanıtı otomatik, salt okunur alanlardır. Bunlar manuel onay yerine geçmez; kayıtların `reference_selection` bölümünde saklanır. Ana/rezerv örneklemin referans yönelimleri ve manuel görünümle uyumu `extended_design_reference_orientation.csv` dosyasında ayrıca raporlanır. Bu alanlar bağımsız `view_deviation_*` alanlarına veya B riskine aktarılmaz. B, genişletilmiş tasarımda kapalı kalır.

## Otomatik ön eleme
02c, dört karşılaştırma modelinden ayrı torchvision Keypoint R-CNN COCO_V1 ile yalnız RGB yarısını işler. Sabit kişi ve nokta uyumu/2B segment eşikleri kullanılır; görünürlük gerçekliği değil vekil kontrolüdür. Eşikler keşifsel ve doğrulanmamıştır; örneklem bağımsız modelin kolay bulduğu karelere kayabilir. Uyum büyüklüğü seçimin sıralamasında veya B/C/V/G/U hesabında kullanılmaz. Otomatik kararlar ayrı JSON, insan kayıtları ayrı journal olarak korunur. İnsan kararları önceliklidir. İlk seçilen otomatik adaylardan 30'a kadar karelik denetim listesi kilitlenir (en az %90 uyum; keşifsel, istatistiksel kanıt değil). Yetersiz kapsamda şüpheli adaylara dönülür. Çift taraf önerisi otomatik fakat bağımsız RGB insan kanıtı yoksa asimetri raporlanmaz. B kapalıdır. Yeni sonuçlar eski v1 ile aynı örneklem değildir.

Denetim ilk eksik seçimden sonra büyüyebilir; önceki uyuşmazlıklar silinmez. Denetim uyumu yetersizse `PHYSIOLOAD_EXTENDED_MANUAL_ONLY=1` ile otomatik adayların seçime girmesi engellenebilir; ilk ve son seçim hücresi tekrar çalıştırılır. Bu yol insan onaylı yeterli örneklem gerektirir. Ön eleme kayıtları ve otomatik/manuel seçim kökeni korunur.

## Yatay kamera yönelimi v2
Gövde eğiminden bağımsız olarak, train dik referanslarından kestirilen sabit dünya dikeyi kullanılır. Her veri setinde en az 8 uyumlu dik referans, en az 2 kişi, %75 yön uyumu ve 15° tolerans gerekir. Kamera rotasyonu ile dikey kamera uzayına taşınır. Kalça ve omuz sağ-sol doğrultuları yatay düzleme izdüşürülür (kalça ağırlığı 2); kamera ışını da yataya izdüşürülür. 30° üzeri omuz-kalça yön uyuşmazlığı veya yetersiz dikey belirsizdir. Dikey kestirimi fiziksel gravite ölçümü değildir; gerçek görüntüde denetlenmelidir. Gövde eğimi ayrı ölçülür; hip hinge için diz/kalça açılarıyla birlikte değerlendirilir. İlk otomatik 02c çalıştırması eski yönelim önerilerini, denetim ve seçim CSV/JSON dosyalarını `before_design_reference_ground_heading_v2` altında yedekleyip aynı v1_design_extended yollarını yeniden üretir. Statik 02, kanıt kuyruğu/görseller ve eski v1 korunur. 03b yeni protokol ve denetim gerektirir.
