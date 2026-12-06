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
- İşlenmiş veri `data/processed/<sürüm>` ve ayrımlar
  `data/splits/<sürüm>` altında manifest ile sürümlenir.
- Colab çıktıları `users/berk-can/` altında kişiye özel tutulur.
- Colab'da Drive bağlanamazsa çalışma durur; veri veya sonuçlar geçici runtime
  diskine sessizce yazılmaz.
- Notebook'lar yerel Jupyter, VS Code yerel kernel, VS Code Colab ve tarayıcı
  Colab ortamlarında aynı akışla çalışır.
- Her deney deterministik bir `run_id` ile açılır; aynı veri sürümü,
  model sürümü, parametre, eşik ve seed aynı koşu klasörünü yeniden açar.
- Koşu kaydı veri sürümü, split hash, model sürümü, eşikler, seed,
  Git commit, cihaz ve durumu (`running/completed/interrupted/failed`) saklar.

Google Drive klasörü: [PhysioLoad_AI_Project](https://drive.google.com/drive/folders/1DLr54GatOzAOhFp_3d9VTbXrqCkr3K-4)

## Klasör yapısı

```text
physioload_env.py              ortam, Drive, kullanıcı ve sürüm yönetimi
physioload/                    yeniden kullanılabilir araştırma kodu
configs/                       deney ve Quality Gate ayarları
data/
  archives/{fit3d.tar.gz,mpi_inf_3dhp.tar}  Drive'daki lisanslı arşivler
  raw/{fit3d,mpi_inf_3dhp,other}  aktif lisanslı ham veri; Git'e girmez
  metadata/<version>/          kişi/deneme/kamera/referans envanteri
  interim/static_frames/       aday sabit kareler
  processed/<version>/         ortak biçime dönüştürülmüş veri
  splits/<version>/            kişi/deneme ayrımları
models/checkpoints/            yerel checkpoint'ler
outputs/{predictions,metrics,figures,reports,logs}
notebooks/                     deney akışı
scripts/                       kurulum, doğrulama ve Drive paketi
tests/                         geometrik ve kalite kapısı testleri
docs/                          mimari, veri erişimi ve kullanım kılavuzları
```

## Notebook sırası

1. `00_environment_check.ipynb` — ortam, Drive görünürlüğü ve bilimsel sözleşme
2. `01_dataset_inventory.ipynb` — Drive TAR doğrulama, güvenli çıkarma, Fit3D/MPI-INF-3DHP envanteri ve kişi bazlı ayrım
3. `02_static_frame_selection.ipynb` — gerçek video/görüntü dizilerinde düşük hareketli kare seçimi
4. `03_pose_model_benchmark.ipynb` — aynı gerçek karelerde ortak `physioload_17` şeması, 3B→2B kamera izdüşümü, MediaPipe/RTMPose PCK ve hız karşılaştırması
5. `04_biomechanics.ipynb` — gerçek tahminlerden açı, yönelim, asimetri, yaklaşık CoM ve fiziksel olarak koşullu moment
6. `05_uncertainty_propagation.ipynb` — train referans hatasından bozunum büyüklüğü ve gerçek ölçüm bazlı Monte Carlo
7. `06_quality_gate_training.ipynb` — train kalibrasyonu ve yalnız validation üzerinde A2/A3/A4 eşik seçimi
8. `07_physical_validity_and_impact_map.ipynb` — dondurulmuş eşiklerle bağımsız ölçüm kararları
9. `08_evaluation_reporting.ipynb` — yalnız test üzerinde A0–A4, risk-kapsama, durum/gerekçe doğruluğu ve köken bilgili HTML/JSON raporu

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
Ham arşiv içeriği `v2` olarak yeniden kullanılır; runtime-yerel kare önbelleği
ve devam edilebilir toplu checkpoint akışı işleme mantığını değiştirdiği için
işlenmiş veri sürümü `v4`'tür. `v4`, proje planındaki kişi/veri seti/split
kapsamını koruyarak her veri seti-split çifti için en fazla 100 denemeyi ve
deneme başına en fazla 3 düşük hareketli kareyi deterministik seçer. Her 10
denemede Drive checkpoint'i alınır. Böylece ham yaklaşık 36 GB veri yeniden
çıkarılmaz ve eski işlenmiş çıktıların üzerine yazılmaz.
Gerçek lisans/erişim kaydı `PHYSIOLOAD_LICENSE_EVIDENCE` ile veya bu proje
sürümündeki `configs/dataset_access.v2.json` kaydıyla verilmelidir.

`06` çalıştırılmadan önce ağır hata tanımı `PHYSIOLOAD_SEVERE_ERROR_DEG` ile
kaydedilir. Gerekçe `PHYSIOLOAD_THRESHOLD_JUSTIFICATION` ile verilebilir; boşsa
10° değeri test verisi görülmeden kaydedilen geçici mühendislik tanımı olarak
açıkça etiketlenir. Bu değer doğrulanmış klinik standart sayılmaz. A2/A3/A4
kabul eşikleri yalnız validation bölümünde seçilir.
Kamera/ölçüm düzlemi uygunluğu tahmin edilmez: doğrulanmış kamera sapmalarını
`{"Fit3D::cam_0": 0.0, "MPI-INF-3DHP::video_0": 12.5}` biçimindeki bir JSON
dosyasında tutup yolunu `PHYSIOLOAD_CAMERA_VIEW_MAP` ile vermek zorunludur.
Statik duruş kapsamı yol adından tahmin edilmez. Manuel semantik etiketler
`PHYSIOLOAD_POSE_LABEL_MAP` ile verilebilir; verilmezse 03 notebooku gerçek ortak
landmark geometrisini pelvis merkezine ve gövde ölçeğine göre normalize edip üç
adsız geometri grubuna ayırır. Statik aday çıktısı proje planındaki asgari
5 kişi, 30 görüntü ve 3 duruş grubu kapsamını sağlamazsa akış durur.
Kaynak paket Git checkout değilse nihai rapor için kaynak commit kimliği
`PHYSIOLOAD_GIT_COMMIT` ile açıkça verilmelidir.

Notebooklar arası çıktılar CSV/JSON/joblib olarak kalıcı alana yazılır. `06`
eşikleri validation'da dondurur; `08` test bölümünde eşik seçmez. Nihai rapor
`outputs/reports/<version>/physioload_a0_a4_report.html` ve aynı adlı JSON yan dosyasıdır.

Gerçek veri notebook zincirinden önce `configs/camera_views.example.json`
dosyasını kopyalayıp doğrulanmış gerçek kamera kimlikleriyle doldurun.
Manuel ve semantik duruş etiketleri varsa `configs/pose_labels.example.json`
kullanılabilir; verilmezse 03 notebooku gerçek, normalize landmark geometrisinden
üç adsız duruş grubu (`geometry_group_1..3`) üretir. Ardından gerekli ortam
değişkenlerini ayarlayıp ön denetimi çalıştırın:

```bash
python scripts/preflight_notebooks.py
```

Ön denetim; Fit3D ve MPI-INF-3DHP arşivlerini, lisans kaydını, sayısal kamera
sapmalarını ve Git commit bilgisini zorunlu tutar. Manuel duruş haritası verilirse
en az üç farklı etiket denetlenir. Örnek/null değerler deney girdisi olarak
kabul edilmez.

Bu proje sürümünde kullanıcı tarafından doğrulanan veri erişimi ve Drive'da
gözlenen arşiv adı/boyutu `configs/dataset_access.v2.json` içinde kayıtlıdır.
Bu kayıt resmî lisans belgesinin yerine geçmez ve ham veriyi yeniden dağıtma izni
olarak yorumlanmaz.

Tüm notebook'ları toplu çalıştıran `scripts/run_all_notebooks.py`, kaynak
notebook'ları değiştirmez. Çalıştırılmış kopyaları Drive'da
`users/<kullanici>/outputs/logs/executed_notebooks/<veri-surumu>/` altına yazar.

## Deney kaydı

FaceQR'daki koşu mantığı PhysioLoad alanına `physioload.experiment` ile
uyarlanmıştır:

```python
from physioload.experiment import start_run

run = start_run(
    env,
    "quality-gate-calibration",
    params={"estimator": "logistic_regression"},
    thresholds={"severe_error_deg": 10.0},
    model_version="quality-gate-logreg-v1",
    seed=42,
)
run.record_metrics({"auroc": 0.91}, split="validation")
run.mark("completed")
```

Checkpoint yapılandırması ve metrikler
`<aşama>/<veri-sürümü>/<run_id>/` ağacında saklanır. Eşik seçimi yalnızca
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

