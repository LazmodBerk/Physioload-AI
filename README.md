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
- Veri, checkpoint ve deney çıktıları Google Drive'da kalıcıdır.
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
  archives/{fit3d,human36m,mpi_inf_3dhp}.tar[.gz]  lisanslı veri; Git'e girmez
  metadata/                    kişi/deneme/kamera/referans envanteri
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

1. `00_environment_check.ipynb` — ortam, GPU, Drive ve yollar
2. `01_dataset_inventory.ipynb` — Fit3D/Human3.6M/MPI-INF-3DHP envanteri ve lisans kaydı
3. `02_static_frame_selection.ipynb` — düşük hareketli sabit kare seçimi
4. `03_pose_model_benchmark.ipynb` — MediaPipe ve RTMPose karşılaştırması
5. `04_biomechanics.ipynb` — açı, yönelim, asimetri, yaklaşık CoM ve koşullu moment
6. `05_uncertainty_propagation.ipynb` — landmark bozunumu ve Monte Carlo analizi
7. `06_quality_gate_training.ipynb` — ölçüm duyarlılığı destekli güvenilirlik kalibrasyonu
8. `07_physical_validity_and_impact_map.ipynb` — fiziksel geçerlilik ve Hata Etki Haritası
9. `08_evaluation_reporting.ipynb` — A0–A4, üç durumlu kararlar ve risk-kapsama raporu

Notebook'lar Drive'daki kanonik dataset arsivlerini once checksum dogrulamali
yerel cache'e kopyalayip guvenli bicimde acar. `01`, Drive'daki
`data/metadata/dataset_inventory.csv` dosyasını okur ve
`Fit3D`, `Human3.6M`, `MPI-INF-3DHP` adlarını ortak biçime getirir. Dosya
yoksa boş bir şablon oluşturur ve gerçek kişi/deneme/kamera bilgileri girilene
kadar çalışmayı durdurur; lisanslı veri setleri için sahte envanter üretmez.

`06` ve `08` içindeki mevcut sayısal örnekler yalnızca sentetik akış
doğrulamasıdır. Kayıtlara `synthetic_only: true` olarak yazılır ve gerçek veri
deneyi ya da yöntem üstünlüğü kanıtı olarak kullanılamaz.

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

Sadece iskeleti hızlı doğrulamak için:

```powershell
python scripts/smoke_test.py
python -m pytest -v  # 49 test passed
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

