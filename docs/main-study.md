# Araştırma önerisi: ön doğrulama ve ana deney

Fit3D ve MPI-INF-3DHP aynen korunur. Ham veri sürümü v2, mevcut pilot v1, bağımsız ana çalışma v1_main (ayrı işlenmiş veri ve çıktı dizinleri). Human3.6M eklenmez. Veri seti farklılığı ve izinler bilimsel raporda belirtilir.

## 1. Pilotun tekrar üretimi

Güncel develop kodunu çekin, aynı kod sürümü ve paketlerle tüm aşamaları yürütün. v1 ve engineering_design ayarıyla 00_environment_check ve gerekirse 01_dataset_inventory. Önceden tamamlanan statik taramayı değiştirmeyin. 02a_reference_validation ortam hücresi ve “Otomatik yönelim, duruş ve RGB–referans seçimi” hücresini çalıştırın; referans yenileme hücresini yalnız r3 dosyaları eksikse `PHYSIOLOAD_REFRESH_REFERENCES=1` ile kullanın. Otomatik tarama kalibre 3B referans/kamera yönelimini MediaPipe RGB tutarlılık denetimiyle birleştirir. 150 ana, 50 rezerv, target_met=True olmalı. Bu mühendislik pilotu otomatik kalite kanıtıdır; bağımsız insan ground-truth'u veya klinik kamera ölçümü değildir.

03–08 sırasıyla çalıştırılır. Yeni deney kimliği eski çıktıların üzerine yazmaz. 08 formatted_tables dizini sunum kopyalarını, ham CSV'ler tam hassasiyeti saklar. A0–A3 karşılaştırması genel ve kişi-makro MAE yönlerini, eşit sonuçları ve olumsuz sonuçları gösterir. U ile gerçek hatanın ilişkisi, ayrı anatomik gösterge/profil ve birim kırılımları, tahmin/referans bozunumları ve geçersiz senaryolar raporlanır. Sentetik kamera kontrolü gerçek B verisi değildir.

## 2. Protokolleri danışmanla sabitleme

00b_research_protocol.ipynb dosyasını çalıştırın. Çıktı: proje veri kökünde research_protocols/static_approval.json ve quality_approval.json. Varsayılan onay false. Gerçek danışman onayı sonrasında gerekçeleri yazın ve confirmed_on_development alanını true yapın. Statik eşiklerin pilotla aynı kalması gerekir; değişiklik gerekirse yalnız geliştirmede tekrar doğrulanır. Testi görerek ölçek/eşik değiştirilmez.

Colab'da her notebookun ortam hücresinden önce (ayrı kernel açıldığında tekrar) aşağıdaki geliştirme ayarını kullanın:

    import os
    from pathlib import Path
    ROOT = Path("/content/drive/MyDrive/PhysioLoad_AI_Project")
    os.environ["PHYSIOLOAD_PROCESSED_VERSION"] = "v1"
    os.environ["PHYSIOLOAD_STUDY_MODE"] = "engineering_design"
    os.environ.pop("PHYSIOLOAD_STATIC_PROTOCOL", None)
    os.environ.pop("PHYSIOLOAD_FROZEN_QUALITY_LOCK", None)
    os.environ["PHYSIOLOAD_QUALITY_PROTOCOL"] = str(ROOT/"research_protocols/quality_approval.json")

Onaylı quality_approval.json aynı kaldığı sürece 03–08 yeniden sırayla çalıştırılır. 06, validation verisinden her iki model için en az üçer derece göstergesinde uygun eşik bulursa approved_development_thresholds.json üretir. Tam dosya yolunu 06'nın çıktısından alın. Bu dosya yoksa main'e geçmeyin. Onaylı protokolün kapsamı model/ölçüm/profil bazındadır; validation yetersiz profil testte otomatik geçerli sayılmaz. Ağırlık ve paket sürümleri kayıtlıdır. Kod commit'i ve eşik dosyası değişmeden ana deney yapılmalıdır.

## 3. Ana deney

**Otomatik hazırlama (yeni, önerilen):** aşağıdaki PHYSIOLOAD_PROCESSED_VERSION değerini `v2_main_auto_5view` seçin. 02b'nin otomatik öneri hücresi referans kamera XYZ'den ön/ön çapraz/yan/arka çapraz/arka yönelimi, frontal düzlem sapmasını ve güvenli duruş önerilerini çıkarır; 1000 adaylık ön seçim oluşturur. Bu etiketler ön doğrulama gerektirir. RGB hizalaması, örtülme ve bağımsız diz karşılaştırılabilirliği kontrolü otomatik varsayılmaz. Yeni geometrik kurallar ve açı sınırları danışmanla geliştirme verisinde doğrulanmalıdır. Nihai seçim onaylı havuzdan deterministik tam 1000 kare alır; beş görünüm yoksa tamamlanmış sayılmaz. Referans sapma alanları çalışma zamanı B alanlarından ayrıdır. Yeni koşu için mevcut başarılı seçimi değiştirmek yerine `v2_main_auto_5view_...` kullanın. Otomatik sonuçlar bilimsel doğrulama değildir.


Aşağıdaki ayarları her ana deney notebookunun ilk ortam hücresinden önce çalıştırın. LOCK yolunu 06'nın gerçek çıktısına göre ayarlayın.

    import os
    from pathlib import Path
    ROOT = Path("/content/drive/MyDrive/PhysioLoad_AI_Project")
    os.environ["PHYSIOLOAD_PROCESSED_VERSION"] = "v2_main_auto_5view"
    os.environ["PHYSIOLOAD_STUDY_MODE"] = "main"
    os.environ.pop("PHYSIOLOAD_QUALITY_PROTOCOL", None)
    os.environ["PHYSIOLOAD_STATIC_PROTOCOL"] = str(ROOT/"research_protocols/static_approval.json")
    os.environ["PHYSIOLOAD_FROZEN_QUALITY_LOCK"] = str(ROOT/"users/berk-can/models/calibrators/v1/approved_development_thresholds.json")
    os.environ["PHYSIOLOAD_MAIN_REVIEW_LIMIT"] = "5000"

Yerelde ROOT yerine kendi kalıcı proje veri dizininizi kullanın. PHYSIOLOAD_DATA_ROOT ve PHYSIOLOAD_ARTIFACTS_ROOT doğru dizinleri göstermelidir.

Sıra: 00_environment_check → 01_dataset_inventory → 02_static_frame_selection → 02b_main_reference_review → 03–08. Ana çalışma için 02a kullanılmaz. 02b'de ortam ve kanıt kuyruğu hücrelerini, referans panelini, bağımsız RGB geometri panelini, son seçim hücresini kullanın. Yalnız birebir aynı SHA256 ile eşleşen geliştirme incelemeleri taşınır. Test adayları model çıktısı/hata görülmeden incelenir; onaylar otomatik değildir. B için yalnız bağımsız sayısal kamera/düzlem kanıtı girilir, yoksa boş kalır. Belirsiz asimetri geçerli sayılmaz. Gerçek örneklem koşulları karşılanmazsa 03 durur. 1000/10 hedefi, 3 duruş, 2 görünüm, iki veri seti ve testte en az 3 kişi/3 duruş/2 görünüm aranır; validation en az 3 kişi. Bu alt sınır istatistiksel güç garantisi değildir. 08 gerçek ortak açı eşleşmelerinden ayrıca kapsamı hesaplar. Adaylar yetmezse mevcut veri setlerinden daha fazla uygun deneme tarayın; eşiği sırf hedef için gevşetmeyin. Eksik hedefi danışmanla kararlaştırmadan tamamlandı saymayın.

## 4. Kontrol dosyaları

- main_selection_coverage.csv / main_candidate_audit.csv / main_projection_failures.csv
- main_selection_status.json: seçimin ve referans dosyasının SHA256 değerleri.
- pose_benchmark.csv / reference_angle_benchmark.csv
- bilateral_asymmetry_coverage.csv / prediction_sensitivity.csv / reference_sensitivity.csv
- validation_profile_thresholds.csv (ana deneyde dondurulmuş geliştirme eşikleri)
- equal_coverage_changes_vs_a0.csv / a0_a3_all_measurement_profiles.csv / sensitivity_error_association.csv
- research_and_design_coverage.csv / g1_g10_verification_matrix.csv / h1_h6_design_status.csv / research_questions_hypotheses_protocol.csv
- experiment_provenance.json / physioload_a0_a4_report.html / formatted_tables/

Ana deneyde eşikler yeniden fit edilmez. Kişi çakışması, kod sürümü, paket sürümü, model ağırlığı ve seçilmiş referansların bütünlüğü denetlenir. A3 üstünlük göstermese bile sonuç bilimsel olarak geçerlidir. Bu düzenleme yazılım akışıdır; gerçek 1000 referanslı görüntü, bağımsız B verisi, danışman onayı ve çalıştırılmış test sonucu yerine geçmez.

### Otomatik hazırlama çıktıları

- reference_review/automatic_reference_proposals.csv: kamera yönelimi, frontal sapma ve kaynak, duruş önerisi, belirsizlik nedeni, kanıt SHA256.
- reference_review/provisional_1000.csv: otomatik ön seçim; onaylı deney verisi değildir.
- main_selection.csv: yalnız uygunluğu doğrulanmış ve dengeli seçilmiş 1000 kare; referans açıları ayrı alanlarda, runtime B kapalı.
- main_selection_coverage.csv: mevcut ana deney koşulları ve five_view_target_met.

Pilot sonuçları ve mevcut 06a B kararı değişmez. Her kare için bağımsız RGB doğrulaması gereken durumlarda paneli kullanın. Gerekli kanıt olmadığında yeni B ağırlığı fit etmeyin.

### Beş sınıflı yönelim ve gerçek örneklem

Kamera XYZ'de anatomik omuz/kalça düzleminden gövde ön yönü ve kamera-gövde ışını hesaplanır. Yönelim sınıfları: [0,22.5) front; [22.5,67.5) front_oblique; [67.5,112.5) side; [112.5,157.5) back_oblique; [157.5,180] back. Sınıra 5 derece yakın örnekler kontrol uyarısı taşır, sayısal sınıf değişmez. Bu gövde yönelimi yerel eklem düzlemi B değildir. Tam frontal düzlem sapması ayrı saklanır. Referans açısı RGB çalışma zamanı risk girdisine taşınmaz.

02 ana tarama kapasitesi varsayılan 300 iş/veri seti/bölüm ve 32 kare/iş; çevre değişkenleriyle artırılabilir. Onaylı durağanlık, projeksiyon ve zaman eşikleri değişmez. 02b varsayılan 5000 aday üretir; ham referanslar önceden taranır, beş sınıfa göre kanıt kuyruğu dengelenir, eski kanıt kayıtları korunur. 1000 hedefinde her görünüm için 200 planlanır; kıtlıkta diğer gerçek örneklerden tamamlanır ve açığı main_five_view_coverage.csv gösterir. Beş sınıfın tamamı, 10 kişi, 3 duruş, iki veri seti, önceki bağımsız bölüm alt sınırları ve tam 1000 gerçek onaylı kare zorunludur. Kişi ayrımı değişmez. Ham referans geometrisi etiketi önerir ama gerçek RGB hizalamasını/örtülmeyi ispatlamaz; inceleme onayı gereklidir.

02b ayrıca v1 pilotunun 150 ana + 50 rezerv manifestini salt okunur denetler. pilot_view_reclassification.csv eski ve yeni etiketi, referans açısını ve başarısızlık nedenini ayrı yazar; eski pilotu ve eski deneyleri güncellemez. Ham arşiv yolları bulunamazsa derece tahmin edilmez. main_reference_view_audit.csv insan etiketiyle sayısal etiketin anlaşmasını ve yeniden sınıflandırmayı kaydeder. Ön/arka eski etiketleri komşu çapraz sınıfa geçebilir; zıt/uyumsuz etiketler çözülmeden ana seçime alınmaz. Başarılı ana seçim değiştirilmek istenirse yeni sürüm kullanılır. Test görüntüleriyle risk ağırlığı/eşik ayarlanmaz.
