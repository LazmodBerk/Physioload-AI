# Tasarım dönemi ve v1 veri sözleşmesi

Fit3D ve MPI-INF-3DHP aktif, Human3.6M erişimi bekleniyor; OpenCap yalnız yöntemsel kaynak. Ham sürüm v2. Kişi bölümü 8/4/4. Teknik ön deneme 30/5/3; bu dönemki bilimsel pilot 150 doğrulanmış RGB–referans görüntüsü, 5 kişi, 3 semantik duruş, 2 görünüm ve 3 ortak referanslı eklem göstergesi. 1000/10 ana deney ikinci döneme aittir.

Kalıcı kök PhysioLoad_AI_Project/data/v1. Alt klasörler metadata, interim, processed, splits, reference_review, models/{checkpoints,calibrators}, outputs/{predictions,metrics,figures,reports,logs}. 03–08 aynı giriş içerik özetiyle engineering_prevalidation_<id> veya main_<id> altına yazılır. Eski dosyalar silinmez. Daha önce kategori/v1 düzenine geçilmişse scripts/migrate_v1_layout.py önce kuru çalışma, sonra --apply; farklı hedef içerikleri elle çözülmeden üzerine yazılmaz.

## Önceki 02 çalışmasını kullanma
1. Ham v2 runtime cache erişilebilir olmalı (gerekiyorsa 01'i çalıştır).
2. Mevcut data/v1/interim/static_frames.csv ve validated_reference_landmarks.csv varsa 02'nin yalnız ortam ve son kanıtlı ön doğrulama hücresini çalıştır.
3. data/v1/reference_review/frame_evidence_queue.csv ve frame_evidence/*.jpg incelenir. Her JPG sol tarafta RGB, sağda referans overlay. JSON şablonları kare anahtarına özgüdür; reviewer, method, review_path, review_sha256, gerçek açıklama ve ilgili doğrulama alanları doldurulmadan kayıt sayılmaz. Kamera görünümü ve düzlem bilgisi ham RGB/kamera metadatasına dayanmalı, referans koordinatları karar girdisi olmamalı. Semantik duruş etiketleri gerçek duruşlara dayanır. Onaylanamayan kayıtları false bırak.
4. Şablonların kopyalarını kullanabilir veya doğrudan doldurabilirsin; PHYSIOLOAD_CAMERA_VIEW_MAP ve PHYSIOLOAD_POSE_LABEL_MAP ile yolları ver. Yeniden yalnız son hücreyi çalıştır. Fit3D dahil doğrulanmış adayların seçilen referans koordinatları yeniden üretilir; başarılı ve başarısız kayıtlar ayrı CSV olur. Review limit daha fazla aday gerekirse artırılır. 150 hedefi + önceden belirlenen 50 rezerv hata değerlerine bakılmadan seçilir.
5. prevalidation_coverage.csv hedef karşılanmışsa 03–08 çalıştır. Model başarısızlıkları gizlenmez; 08 en az üç ortak açı ve geçerli kapsamı yeniden kontrol eder. 02 ağır tarama yeniden gerektiğinde imzalı çoklu tablo checkpoint'i kullanılır; önceki tarama sonuçlarını silme. Onaysız statik eşikler fixed_pilot kalır; pilot bağımsız test değildir.
6. 08 G1–G10 tasarım/teknik/deney kanıtı ayrımını, H1–H6 ve AS/HP raporlarını üretir. Sentetik test gerçek biyomekanik doğruluk değildir. Ana deney için geliştirmede gerekçeli statik ve kalite protokolü kilidi gerekir; final bağımsız test ancak bu koşullarda raporlanır.

İlerleme terminal ASCII, sonuç tabloları Jupyter/Pandas. Lisanslı görüntüler ve kanıt dosyaları Git'e eklenmez. 
