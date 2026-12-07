# Araştırma önerisi uyum revizyonu

Sürüm: `v1`. Ham arşiv v2; Fit3D ve MPI-INF-3DHP, 50/25/25 kişi temelli ayrım korunur. Human3.6M erişimi sağlanana kadar kullanılmaz.

## Çalıştırma ve doğrulama

00–08 sırasıyla çalıştırılır. 02 geliştirme eşik taraması, statik referans kapsamı ve inceleme kuyruğu üretir. MPI numerik izdüşüm tutarlılığı pilot olarak işlenebilir; Fit3D doğrulanmamış referansları referans tablosuna girmez. Gerçek RGB zaman/anatomi eşleşmesi ve doğrulanmış duruş/görünüm olmadan nihai hedefler karşılanmış sayılmaz.

- `PHYSIOLOAD_CAMERA_VIEW_MAP`: gerçek JSON; öncelikli anahtar dataset::subject::trial::camera, alternatif dataset::camera yalnız bütün ilgili kayıtlar doğrulanmışsa. Alanlar: label, view_verified, view_evidence, deviation_deg, plane_valid, bilateral_comparable, fit3d_overlay_verified, fit3d_overlay_evidence, rgb_alignment_verified, alignment_evidence, fps.
- `PHYSIOLOAD_POSE_LABEL_MAP`: image_id::sample_frame, image_id veya trial_id anahtarı; değer label, verified, evidence nesnesi. Gerçek anatomik etiketleri önceden belirleyin; test hatalarına bakmadan değerlendirin.
- `PHYSIOLOAD_STATIC_PROTOCOL`, `PHYSIOLOAD_QUALITY_PROTOCOL`: isteğe bağlı JSON override. Geliştirme verisiyle gerçekten doğrulanmış ölçek/eşikler için confirmed_on_development ve gerekçe kullanılır. Örnek sayısı tek başına onay değildir.
- `PHYSIOLOAD_REVIEW_ALL_POSES=1`: bütün seçili aday görüntüleri inceleme kuyruğuna yazmak için. Lisanslı görüntüler özel çalışma alanında kalmalı; Git'e eklenmez.
- Her metadata/protokol değişikliğinde yeni PHYSIOLOAD_PROCESSED_VERSION kullanın; ham v2 arşivlerini silmeyin.

02 çıktıları: data_suitability.csv, static_reference_coverage.csv, static_development_threshold_sweep.csv, reference_and_pose_review_queue.csv. İnceleme görüntüleri `users/berk-can/outputs/reference_review/v1`; CSV ve raporlar kullanıcıya özel çıktı kategorilerinin `v1` klasörlerindedir. Paylaşılan veri yalnız `data/{metadata,interim,processed,splits}/v1` altında tutulur. Tek görüntü tüm denemeleri doğrulamaz; görünürlük bağımsız etiketlenmediyse doğrulanmış örtülme iddiası yapılmaz.

08, ortak doğrulanmış referans çiftlerinde 150/5 ve 1000/10 hedeflerini, 3 duruş, 3 açı, 2 görünüm, G1–G10 kanıt durumunu; A0–A3 eşit kapsama, A4 ayrı karar dağılımı ve kişi kümeli bootstrap sonuçlarını raporlar. Sentetik dış yük kontrolü gerçek moment doğruluğu değildir. Tüm notebookların biçim/sözdizimi kontrolü gerçek veriyle uçtan uca doğrulamaya eşdeğer değildir.

İlerleme terminal metnidir; özet sonuçlar Jupyter/Pandas tablolarıdır; bilimsel hesaplamalar ve eşikler değişmez. 02 ilerleme çubuğu checkpoint değildir.
