# PhysioLoad AI

PhysioLoad AI, tek RGB görüntüsünden statik duruşun seçilmiş biyomekanik
göstergelerini hesaplayan ve her çıktının fiziksel hesaplanabilirliğini, hata
duyarlılığını ve güvenilirliğini ayrı değerlendiren bir araştırma projesidir.
Sistem gerçek yer tepki kuvveti, basınç merkezi, kas
kuvveti veya klinik tanı ürettiğini iddia etmez. Ölçek, görüş açısı ya da dış
yük tanımı doğrulanamıyorsa ilgili mekanik çıktı Quality Gate tarafından
reddedilir.

## Çalışma modeli

FaceQR ile aynı çalışma ilkeleri korunur:

- Kod yerel Git çalışma ağacında veya Colab runtime'ında çalışır.
- Lisanslı TAR arşivleri, checkpoint'ler ve deney çıktıları Google Drive'da
  kalıcıdır. Çalışma sırasında TAR önce yerel runtime diskine kopyalanır ve ham
  veri yerelde çıkarılır; poz/ölçüm işlemleri Drive mount üzerinden yapılmaz.
- Aktif tasarım verisi fiziksel `data/<kategori>/design_final`, kullanıcı modelleri ve çıktıları `users/berk-can/{models,outputs}/<kategori>/design_final` altında; bilimsel sürüm kimliği manifestlerde `v1_design_extended` olarak korunur.
- Uzun işlemler tqdm ile tamamlanan birim sayısı, hız ve tahmini kalan süreyi gösterir.
- Colab'da Drive bağlanamazsa çalışma durur; veri veya sonuçlar geçici runtime
  diskine sessizce yazılmaz.
- Notebook'lar yerel Jupyter, VS Code yerel kernel, VS Code Colab ve tarayıcı
  Colab ortamlarında aynı akışla çalışır.
- Notebooklar sürümlü manifestler, eşik kilidi ve deney kökeni kaydı kullanır.
- Bağımsız `physioload.experiment` yardımcı modülü deterministik run_id desteğini korur.

Google Drive klasörü: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

Nihai depolama düzeninde bilimsel `v1_design_extended` kimliği fiziksel
`design_final` klasörüne, kayıtlı deney `four_model_pilot` klasörüne ve dört
modelli çıkarım `four_model_inference` klasörüne çözülür. Orijinal deney
kimlikleri, commit ve SHA256 kayıtları manifestlerde değişmeden kalır. Ayrıntılı
yol eşleştirmesi ve geri alma adımları:
[final storage layout](docs/final-storage-layout.md).

## Klasör yapısı

```text
physioload_env.py              ortam, Drive, kullanıcı ve sürüm yönetimi
physioload/                    yeniden kullanılabilir araştırma kodu
configs/                       deney ve Quality Gate ayarları
data/
  archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}
  raw/                         yerel ham cache
  {metadata,interim,processed,splits}/design_final/
users/berk-can/
  models/{checkpoints,calibrators}/design_final/
  outputs/{predictions,metrics,figures,reports,logs}/design_final/
  outputs/figures/design_final/reference_review/anatomical_lr_r3/
notebooks/                     deney akışı
scripts/                       kurulum, doğrulama ve Drive paketi
tests/                         geometrik ve kalite kapısı testleri
docs/                          mimari, veri erişimi ve kullanım kılavuzları
```

## Notebook sırası

1. `00_environment_check.ipynb` — ortam, Drive görünürlüğü ve bilimsel sözleşme
2. `01_dataset_inventory.ipynb` — Drive TAR doğrulama, güvenli çıkarma, Fit3D/MPI-INF-3DHP envanteri ve kişi bazlı ayrım
3. `02_static_frame_selection.ipynb` — eşlenmiş referans yörüngelerinde eklem hızı ve açı değişim hızıyla statik aralık seçimi
4. `02c_extended_design_review.ipynb` — kayıtlı 150+50 tasarım seçimini ve insan denetimini doğrular
5. `03b_extended_design_benchmark.ipynb` — dört modeli ortak landmark şemasında doğrular
6. `04_biomechanics.ipynb` — gerçek tahminlerden açı, yönelim, asimetri, yaklaşık CoM ve fiziksel olarak koşullu moment
7. `05_uncertainty_propagation.ipynb` — üç normalize bozunum düzeyi, iki eksen ve iki yönle tahmin/referans duyarlılığı
8. `06_quality_gate_training.ipynb` — A0–A3 risk puanı ve yalnız validation üzerinde eşik kilidi
9. `07_physical_validity_and_impact_map.ipynb` — dondurulmuş eşiklerle bağımsız ölçüm kararları
10. `08_evaluation_reporting.ipynb` — eşit kapsamada A0–A3, A4 test kararları, G1–G10 matrisi ve deney kökeni raporu

`09_reserve_completion.ipynb`, eksik iki kareyi rezervden tamamlayan tek seferlik
ek deneydir (148 → 150 ortak kare); aktif Run All sırasının parçası değildir.
Sonuç özeti: [demo/DESIGN_SCOPE.md](demo/DESIGN_SCOPE.md).

Tasarım demosu macOS'ta `PhysioLoad_AI.command` ile açılır; ayrıntılar
[demo/README.md](demo/README.md) içindedir.

`03_pose_model_benchmark`, `03a_extended_model_benchmark` ve
`06a_camera_view_risk_pilot` yalnız tarihsel kaynaklardır; aktif Run All
sırasının parçası değildir.

Aktif veri sürümü Fit3D ve MPI-INF-3DHP kullanır. Human3.6M erişim izni
alınmadığı için mevcut deney kapsamı dışındadır. Colab'da `01` notebooku
`PHYSIOLOAD_DRIVE_ARCHIVE_FOLDER_URL` ile belirtilen, varsayılan kimliği
`1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh` olan lisanslı Drive klasörüne kullanıcının
oturum açmış hesabıyla erişir. `fit3d.tar.gz` ve `mpi_inf_3dhp.tar` dosyalarının
adları ve tam boyutları kopyalamadan önce doğrulanır. Arşivler bağlı Drive'dan
`rsync --partial` ile geçici olarak `/content/physioload-data/archives` altına
kopyalanır, SHA-256 kaydıyla güvenli
biçimde `/content/physioload-data/data/raw/v2` altında açılır ve sonraki
notebooklar yalnız bu yerel açılmış veriyi kullanır. Colab'da başarılı çıkarma
sonrasında geçici TAR'lar varsayılan olarak silinir; çıkarılmış veri runtime
boyunca yeniden kullanılır.
Ham arşiv sürümü `v2`, aktif mantıksal veri sürümü `v1_design_extended`, fiziksel klasör `design_final`dır. Resume modunda ham arşivler yeniden çıkarılmaz.
02, veri seti/split başına en fazla 150 medya işi ve iş başına en fazla
16 statik aralık temsilcisi seçer. Bu üst sınırlar hedeflerin karşılandığı
anlamına gelmez. Tarihsel 03, poz sonuçlarını 10 işlik checkpoint gruplarında kaydeder; aktif 03b nihai dört model CSV dosyalarını kullanır.

### Araştırma protokolü

A0 kritik landmark güveni (C), A1 görünürlük (V), A2 kamera/düzlem ve
geometri (B/G), A3 tahmin duyarlılığı (U), A4 fiziksel hesaplanabilirlik ve
kilitli eşik kararını değerlendirir. A0–A3 mevcut özelliklerin ortalamasını
kullanır; eksik görünürlük puanı uydurulmaz. 05, 0.001/0.002/0.004 görüntü
köşegeni oranlarında x/y ve ± bozunum uygular; Monte Carlo ana deney değildir.
Zamansal medyan yalnız `PHYSIOLOAD_RUN_TEMPORAL_AUX=1` ile ayrı alt deneydir.
Logistic regression eski yardımcı deney desteği olarak kalır, v1 ana risk
skorunun yerine geçmez.

30 görüntü/5 kişi/3 duruş tasarım ön denemesi; bu dönem için zorunlu mühendislik
ön doğrulaması 150 eşlenmiş görüntü/5 kişi/3 doğrulanmış semantik duruş/2
doğrulanmış görünüm ve en az üç ortak referanslı eklem göstergesidir. 1000 eşlenmiş görüntü/10 kişi/3 duruş/3 eklem
göstergesi/2 görünüm ana deney hedefi ikinci dönem işidir. 08 bu hedefleri ortak
doğrulanmış referans çiftlerinden ayrı ayrı denetler; tasarım teslimini ana deney
tamamlanmış gibi göstermez.
G1–G10 kanıt durumu ve kişi kümeli HP2 bootstrap raporlanır; geçici MPI
referansları ayrı pilot çıktısında kalır.
Kişi bazlı ayrım her veri setinde korunur. Test üzerinde eşik seçilmez.
Sekizer kişili iki aktif veri seti ayrı ayrı 4 train, 2 validation ve 2 test
olarak bölünür; birleşik kişi dağılımı 8/4/4'tür.

### Gerçek veri ve pilot ayarları

- `PHYSIOLOAD_DATASET_ARCHIVE_ROOT`: yerel veya bağlı arşiv dizini.
- `PHYSIOLOAD_STAGE_AND_EXTRACT=1`: yerel ilk çıkarma için.
- `PHYSIOLOAD_CAMERA_VIEW_MAP`: isteğe bağlı kamera JSON'u. Doğrulanmış
  görünüm, RGB–referans eşleşmesi ve Fit3D örtüşmesi için gerçek inceleme
  kanıtı gerekir; kamera kimliği tek başına doğrulanmış görünüm sayılmaz.
- `PHYSIOLOAD_POSE_LABEL_MAP`: gerçek deneme/görüntü/kare anahtarına
  `{"label": "...", "verified": true, "evidence": "..."}` nesnesi. Eksik
  etiket unknown kalır; adsız geometri grupları semantik hedefe sayılmaz.
- `PHYSIOLOAD_STUDY_MODE=engineering_design`: 03'ü 02 sonunda üretilen kanıtlı
  150 karelik `data/processed/design_final/prevalidation_selection.csv` ile sınırlar.
  Uzun 02 taraması daha önce tamamlandıysa ortam hücresi ile 02'nin son
  "Kanıtlı ön doğrulama" hücresini çalıştırmak yeterlidir. Bu hücre kanıt
  uydurmaz; boş JSON şablonlarını `users/berk-can/outputs/figures/design_final/reference_review` altında üretir.
- `PHYSIOLOAD_STATIC_PROTOCOL` ve `PHYSIOLOAD_QUALITY_PROTOCOL`: isteğe
  bağlı JSON ayarları. YAML notebook varsayılanlarını belgeler, otomatik
  yüklenmez. Açık geliştirme onayı ve gerekçe olmadan pilot durum korunur.
  02 geliştirme taramasını testten önce kaydeder; 06 yalnız validation ile eşik seçer.
- `PHYSIOLOAD_REVIEW_ALL_POSES=1`: seçilen tüm aday kareleri inceleme için kaydet.
  İnceleme görselleri özel runtime/Drive alanında tutulur; Git'e yüklenmez.
- `PHYSIOLOAD_VERIFIED_LOAD_MAP`: koşullu dış yük tanımı, yalnız doğrulanmış
  fiziksel girdilerle. Eksik yükte moment reddedilir.
- `PHYSIOLOAD_PROCESSED_VERSION=v1_design_extended`: kayıtlı tasarım için; yeni tasarım ayrı mantıksal sürüm gerektirir.
- `PHYSIOLOAD_CODE_ROOT`: yerel checkout yolu; kaynak pakette
  `PHYSIOLOAD_GIT_COMMIT` gerekir.

```bash
python scripts/preflight_notebooks.py
python scripts/prepare_prevalidation.py --camera-map /path/camera.json --pose-map /path/pose.json
python scripts/build_rich_notebooks.py
python -m pytest -q
```

Eski data/v1 veya kullanıcıya ait sürüm-önce çıktı düzeni
varsa önce kuru çalıştırma yapın. Araç farklı bir hedef dosyanın üzerine yazmaz
ve kaynakları silmez:

```bash
python scripts/migrate_v1_layout.py /content/drive/MyDrive/PhysioLoad_AI_Project
python scripts/migrate_v1_layout.py /content/drive/MyDrive/PhysioLoad_AI_Project --apply
```

Notebook üretici artık kanonik notebookları doğrular; eski hücreleri
yeniden yazmaz. Temiz bir kopya için
`python scripts/build_rich_notebooks.py --output-dir /tmp/physioload-notebooks`.
Ön denetimin geçmesi nihai veri doğrulaması değildir. Rapor
`users/berk-can/outputs/reports/design_final/four_model_pilot/physioload_a0_a4_report.html` ve
`experiment_provenance.json`, G1–G10 CSV dosyalarını içerir.

Bu proje sürümünde kullanıcı tarafından doğrulanan veri erişimi ve Drive'da
gözlenen arşiv adı/boyutu `configs/dataset_access.v2.json` içinde kayıtlıdır.
Bu kayıt resmî lisans belgesinin yerine geçmez ve ham veriyi yeniden dağıtma izni
olarak yorumlanmaz.

Tüm notebook'ları toplu çalıştıran `scripts/run_all_notebooks.py`, kaynak
notebook'ları değiştirmez. Çalıştırılmış kopyaları Drive'da
`users/berk-can/outputs/logs/design_final/executed_notebooks/` altına yazar.

## Deney kaydı

Aşağıdaki bağımsız yardımcı örnek, ana v1 notebook akışının parçası değildir; örnek metrik gerçek deney sonucu değildir.

```python
from physioload.experiment import start_run

run = start_run(
    env,
    "quality-gate-calibration",
    params={"estimator": "example"},
    thresholds={"severe_error_deg": 10.0},
    model_version="example-v1",
    seed=42,
)
run.record_metrics({"auroc": 0.91}, split="validation", synthetic_only=True)
run.mark("completed")
```

Checkpoint yapılandırması ve metrikler ilgili kullanıcı klasöründe
`<kategori>/<veri-sürümü>/<aşama>/<run_id>/` ağacında saklanır. Eşik seçimi yalnızca
validation bölümünde yapılır; test sonuçları eşik ayarlamak için kullanılmaz.

Ana karar sırası fiziksel geçerlilik, ölçüm duyarlılığı ve Ölçüm Bazlı Kalite
Kapısıdır. Çıktılar `ACCEPTED`, `REJECTED` veya `NOT_COMPUTABLE` durumlarından
biriyle ve gerekçe kodlarıyla raporlanır.

## Hızlı kurulum

Windows PowerShell:

```powershell
.\scripts\init.ps1
.\.venv\Scripts\Activate.ps1
jupyter lab
```

Linux/macOS/Colab benzeri Bash ortamı:

```bash
./scripts/init.sh
source .venv/bin/activate
jupyter lab
```

Kod çekirdeğini hızlı doğrulamak için:

```powershell
python scripts/smoke_test.py
python -m pytest -q
```

VS Code + Colab adımları için [kullanım kılavuzuna](docs/vscode-colab-kullanim.md)
bakın.

Ayrıntılı metadata ve protokol incelemesi: [Araştırma uyum kılavuzu](docs/research-audit.md).

## Bilimsel sınırlar

- Tek görüntüden doğrulanmış GRF, ayaklar arası yük paylaşımı veya gerçek CoP
  üretilmez.
- Yaklaşık CoM antropometrik varsayımlara dayalı konumsal bir kestirimdir.
- N·m hesabı yalnızca metrik ölçek, yük kütlesi, uygulama noktası ve kuvvet
  doğrultusu tanımlandığında yapılır.
- Sanal yük deneyi analitik doğrulamadır; gerçek ölçüm olarak raporlanmaz.
- Sayısal eşikler literatür, veri uygunluğu ve validasyon sonuçlarıyla
  belirlenecek; yapılandırmadaki başlangıç değerleri bilimsel standart olarak
  sunulmayacaktır.


## İlerleme ve yeni çıktı sürümü

02, train/validation ve test medya işlerini ayrı gösterir; 03 kayıtlı checkpoint sayısından devam eder. 01 arşiv kopyası/özeti/güvenli çıkarma ve medya denetimini, 04–08 ölçüm/bozunum/karar/rapor aşamalarını gösterir. ETA geçmiş hızdan tahmindir; arşiv güvenlik taramasında toplam bilinmediğinde yalnız iş sayısı görünür. 02 imzalı medya işi checkpoint'leri kullanır. Eski `data/v1` sonuçları yalnız yukarıdaki açık, güvenli geçiş komutuyla mevcut kategori/v1 ve kullanıcı dizinlerine kopyalanır. Ham v2 cache uygunsa yeniden kullanılır. `.env.example` şablondur; aktif kernel ortamında kayıtlı tasarım için PHYSIOLOAD_PROCESSED_VERSION=v1_design_extended olduğundan emin olun.

### Terminal biçiminde çıktı

Notebook ilerleme çubukları `physioload.terminal` üzerinden ASCII metin olarak gösterilir; Jupyter widget'ı kullanılmaz. Notebook çıktısında 5 saniye veya daha seyrek güncellemeler yeni satır olarak yazılır; gerçek terminalde aynı satır yenilenir. `rsync --progress` çıktı akışı doğrudan notebook stdout'una aktarılır (aktarılan boyut, yüzde, hız ve ETA). Özet sonuçlar, veri envanteri ve değerlendirmeler Jupyter/Pandas tabloları olarak gösterilir; yalnız ilerleme ve işlem günlükleri terminal metnidir. CSV/HTML/PNG dosyaları kullanıcı çıktı ağacına yazılır.

## Güncel ön doğrulama

# Tasarım dönemi ve v1 veri sözleşmesi

Fit3D ve MPI-INF-3DHP aktif, Human3.6M erişim izni alınamadığı için bu deneyin kapsamı dışında; OpenCap yalnız yöntemsel kaynak. Ham sürüm v2. Kişi bölümü 8/4/4. Teknik ön deneme 30/5/3; bu dönemki bilimsel pilot 150 doğrulanmış RGB–referans görüntüsü, 5 kişi, 3 semantik duruş, 2 görünüm ve 3 ortak referanslı eklem göstergesi. 1000/10 ana deney ikinci döneme aittir.

Aktif fiziksel veri kategorileri `PhysioLoad_AI_Project/data/{metadata,interim,processed,splits}/design_final`; modeller ve sonuçlar aynı `design_final` sürüm klasörlerinde tutulur. Kayıtlı deney alt klasörü `four_model_pilot`, inceleme kanıtları `outputs/figures/design_final/reference_review/anatomical_lr_r3/` altındadır. Bilimsel `v1_design_extended` ve hashli deney kimliği manifestlerde değişmez.

## Önceki 02 çalışmasını kullanma
1. Ham v2 runtime cache erişilebilir olmalı (gerekiyorsa 01'i çalıştır).
2. Mevcut `data/interim/design_final/static_frames.csv` ve `validated_reference_landmarks.csv` varsa 02'nin yalnız ortam ve son kanıtlı ön doğrulama hücresini çalıştır.
3. `users/berk-can/outputs/figures/design_final/reference_review/anatomical_lr_r3/frame_evidence_queue.csv` ve `frame_evidence/*.jpg` incelenir. Her JPG sol tarafta RGB, sağda referans overlay. JSON şablonları kare anahtarına özgüdür; reviewer, method, review_path, review_sha256, gerçek açıklama ve ilgili doğrulama alanları doldurulmadan kayıt sayılmaz. Kamera görünümü ve düzlem bilgisi ham RGB/kamera metadatasına dayanmalı, referans koordinatları karar girdisi olmamalı. Semantik duruş etiketleri gerçek duruşlara dayanır. Onaylanamayan kayıtları false bırak.
4. Şablonların kopyalarını kullanabilir veya doğrudan doldurabilirsin; PHYSIOLOAD_CAMERA_VIEW_MAP ve PHYSIOLOAD_POSE_LABEL_MAP ile yolları ver. Yeniden yalnız son hücreyi çalıştır. Fit3D dahil doğrulanmış adayların seçilen referans koordinatları yeniden üretilir; başarılı ve başarısız kayıtlar ayrı CSV olur. Review limit daha fazla aday gerekirse artırılır. 150 hedefi + önceden belirlenen 50 rezerv hata değerlerine bakılmadan seçilir.
5. prevalidation_coverage.csv hedef karşılanmışsa 03–08 çalıştır. Model başarısızlıkları gizlenmez; 08 en az üç ortak açı ve geçerli kapsamı yeniden kontrol eder. 02 ağır tarama yeniden gerektiğinde imzalı çoklu tablo checkpoint'i kullanılır; önceki tarama sonuçlarını silme. Onaysız statik eşikler fixed_pilot kalır; pilot bağımsız test değildir.
6. 08 G1–G10 tasarım/teknik/deney kanıtı ayrımını, H1–H6 ve AS/HP raporlarını üretir. Sentetik test gerçek biyomekanik doğruluk değildir. Ana deney için geliştirmede gerekçeli statik ve kalite protokolü kilidi gerekir; final bağımsız test ancak bu koşullarda raporlanır.

İlerleme terminal ASCII, sonuç tabloları Jupyter/Pandas. Lisanslı görüntüler ve kanıt dosyaları Git'e eklenmez. 

Statik tarama checkpoint ve geçmişi `data/interim/design_final/` altında; poz çıkarım checkpoint'leri `users/berk-can/models/checkpoints/design_final/four_model_pilot/pose_checkpoint/` altında. Yol çözümleyici eski mutlak inceleme yollarını fiziksel düzenle eşler; dosya özetleri doğrulanmadan kanıt kaydı değiştirilmez. Ham arşiv ve runtime v2 cache değişmez.

## 02a — Manuel referans incelemesi

02'nin mevcut inceleme görsellerini kullanan yardımcı notebook: `notebooks/02a_reference_validation.ipynb`. 02 sonrasında, 03 öncesinde açın; [adım adım kullanım](docs/reference-review.md). 9 ana notebook korunur; doğrulama paneli ayrı yardımcı notebooktur.

### Fit3D sağ-sol referans düzeltmesi (fit3d_lr_r2)

Fit3D J25 alt uzuv indeksleri anatomik sol 1–3, sağ 4–6 olarak düzeltildi; üst uzuv ve MPI eşlemeleri değişmedi. Önceki RGB/overlay incelemesinde gözlenen ters etiketleme ile uyumlu olan bu değişiklik, [bağımsız Fit3D benchmark protokolündeki](https://github.com/Nestpr/fit3d-3d-pose-benchmark#evaluation-protocol) bacak tarafı uyuşmazlığıyla da tutarlıdır; yeni gerçek görüntülerde tekrar kontrol edilmelidir. İşlenmiş v1 ve ham v2 korunur. Eski inceleme kayıtları reference_review kökünde tarihsel kanıt olarak kalır, yeni inceleme alt klasörü `fit3d_lr_r2` kullanılır. 02'nin tamamını yeniden çalıştırın; yeni imzalı statik checkpoint ve protokol ayrı dizindedir. Sonra 02a'yı açın. Eski seçimleri/haritaları yeniden kullanmayın. 03 güncel eşleme işareti olmayan sonuçları reddeder. Ham arşivler silinmez.

### MPI alt uzuv düzeltmesi ve hızlı pilot yenileme (anatomical_lr_r3)

MPI TRAIN 28 anatomik sol kalça/diz/ayak bileği 18/19/20, sağ 23/24/25. Fit3D r2 eşlemesi korunur. r2 tasarım modu için tam 02 tekrarına gerek yok: güncel 02a ilk kod hücresi (bootstrap) ve ardından `refresh_pilot_references` hücresi. Statik adayların kimlikleri korunur; r2 referans CSV'leri `_history/reference_mapping/fit3d_lr_r2` altında yedeklenir. MPI etiketleri değiştirilir, yeni MPI RGB/overlay kanıtları üretilir; aynı hash'e sahip Fit3D görselleri kopyalanabilir. Eski onaylar aktarılmaz. Ham v2 önbelleği eksikse 01 ile geri yükleyin. Ana çalışma için tam 02 gerekir. Yeni `anatomical_lr_r3` klasöründe inceleme yapılır. 150 ana + 50 rezerv ayrı CSV ve referans dosyalarında tutulur; `prevalidation_selection.csv` yalnız ana seti içerir, `prevalidation_reserve.csv` ve `prevalidation_reserve_reference_landmarks.csv` rezervdir. `target_met` iki veri seti, kapsama ve rezerv koşullarını gerektirir. Yeni MPI görsellerinde anatomik eşleme yeniden görsel kontrol edilmelidir.


### Referanstan bağımsız kalite protokolü (rgb_independent_profiles_v2)

Mevcut r3 inceleme ve ham v2 verilerini koruyun. 02a'nın ilk ortam hücresini ve son seçim hücresini çalıştırın. 02'nin uzun taramasını ve referans eşleme yenilemesini tekrar yapmayın. Ham v2 cache yoksa önce 01 ile geri yükleyin.

`independent_geometry_review.json` aynı kanıt klasöründe saklanır. Yalnız sol RGB yarısını gösteren yeni 02a panelinden, iki diz zincirinin 2B karşılaştırılabilirliği ve varsa bağımsız sayısal kamera sapması kayıt altına alınır. İnceleme kimliği tam JPEG SHA-256 ile sabit sol yarı dönüşümüne bağlanır. AI destekli görsel kararlar insan/danışman incelemesine açıktır. Referans iskeleti/3B noktalar risk girdisi değildir. Gerçek sayısal açı yoksa B eksik kalır; eski referans destekli açıları içeri almayın. B ancak kaynak ve yöntem kanıtı bulunan bağımsız kamera/düzlem bilgisi veya RGB kestirimiyle kullanılabilir. Çift taraflı asimetri yalnız karşılaştırılabilir iki 2B diz zincirinde hesaplanır; 3B açı veya yük dağılımı değildir.

C ve görüntü geometrisi için G zorunlu; modelin sağladığı V, bağımsız B ve tahmin kaynaklı U mevcutsa önceden tanımlı iç içe profillerde eklenir. Eksik özellik sıfırlanmaz; U içermeyen A3, HP2 birincil kıyasına alınmaz. RTMPose'da ayrı görünürlük skoru uydurulmaz. Eşikler model/gösterge/profil bazında yalnız validation verisinden, en az üç farklı kişi ve değişken riskle, kişi-makro MAE minimizasyonu ve her kişi için asgari kapsama ile seçilir. Yetersiz profiller sabit pilot kalır. Açık geliştirme protokolü onayı ve iki modelde en az üçer kalibre derece göstergesi sağlanmadan bağımsız ana deney kilidi oluşmaz. Validation sonuçları bağımsız test başarısı sayılmaz.

02a sonrası 03–08'i sırayla yeniden çalıştırın. Yeni risk protokolü farklı deney kimliği oluşturur; eski çıktı ve checkpoint'lerle karıştırılmaz. 02a'da `target_met`, `bilateral_comparable`, `reserve_bilateral_comparable`, `validation_subjects` ve `with_view_deviation`; 04'te `bilateral_asymmetry_coverage.csv`; 06'da `validation_profile_thresholds.csv`; 07'de `threshold_origin` ve üç durum; 08'de `primary_risk_pool_coverage.csv` ve eşit kapsama raporları incelenir. Sayısal kamera açısı, danışman onayı veya fiziksel girdi yoksa bu eksiklikler açıkça raporlanır.
