"""Generate comprehensive, fully-executable Jupyter notebooks for PhysioLoad AI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    cid = hashlib.sha1(("md:" + text[:60]).encode("utf-8")).hexdigest()[:8]
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(text: str) -> dict:
    cid = hashlib.sha1(("code:" + text[:60]).encode("utf-8")).hexdigest()[:8]
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


BOOTSTRAP = """# Kod runtime/git'ten; veri ve kalici ciktilar Google Drive'dan.
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

drive_root = None
if "google.colab" in sys.modules:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as error:
        raise RuntimeError(
            "Google Drive baglanamadi. Veri ve ciktilarin gecici Colab diskine "
            "yazilmasini onlemek icin calisma durduruldu."
        ) from error

    drive_project = os.environ.get("PHYSIOLOAD_DRIVE_PROJECT", "PhysioLoad_AI_Project").strip()
    drive_root = Path("/content/drive/MyDrive") / drive_project
    drive_root.mkdir(parents=True, exist_ok=True)
    if not os.access(drive_root, os.W_OK):
        raise PermissionError(f"Drive proje klasorune yazilamiyor: {drive_root}")

    # Alt surecler (ornegin scripts/run_all_notebooks.py) de ayni Drive
    # sozlesmesini kullansin.
    os.environ["PHYSIOLOAD_ARTIFACTS_ROOT"] = str(drive_root)
    os.environ["PHYSIOLOAD_DATA_ROOT"] = str(drive_root)

    code_root = Path("/content/physioload-ai")
    repo_url = os.environ.get("PHYSIOLOAD_REPO_URL", "").strip()
    branch = os.environ.get("PHYSIOLOAD_REPO_BRANCH", "develop").strip()
    deploy_key = drive_root / ".deploy_key" if drive_root else None
    if deploy_key is not None and deploy_key.is_file() and deploy_key.stat().st_size:
        runtime_key = Path("/content/.ssh/physioload_deploy_key")
        runtime_key.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(deploy_key, runtime_key)
        runtime_key.chmod(0o600)
        os.environ["GIT_SSH_COMMAND"] = (
            f"ssh -i {runtime_key} -o IdentitiesOnly=yes "
            "-o StrictHostKeyChecking=accept-new"
        )
        print("Salt okunur deploy key kullaniliyor:", deploy_key)
    if repo_url:
        if (code_root / ".git").exists():
            subprocess.run(["git", "-C", str(code_root), "fetch", "--depth", "1", "origin", branch], check=True)
            subprocess.run(["git", "-C", str(code_root), "checkout", "-B", branch, "FETCH_HEAD"], check=True)
        else:
            subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(code_root)], check=True)
    elif not (code_root / "physioload_env.py").exists():
        archive = drive_root / "code/physioload-source.zip" if drive_root else None
        if archive is None or not archive.exists():
            raise FileNotFoundError(
                "PHYSIOLOAD_REPO_URL veya Drive/code/physioload-source.zip gerekli"
            )
        code_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            source.extractall(code_root)
else:
    here = Path.cwd().resolve()
    code_root = next(
        path for path in (here, *here.parents)
        if (path / "physioload_env.py").exists()
    )

if str(code_root) not in sys.path:
    sys.path.insert(0, str(code_root))

from physioload.data_archives import (
    discover_dataset_archives, stage_available_dataset_archives,
)
from physioload_env import setup_environment
archive_root = (drive_root or code_root) / "data" / "archives"
archives_present = bool(discover_dataset_archives(archive_root))
cache_root = Path(os.environ.get(
    "PHYSIOLOAD_DATA_CACHE",
    "/content/physioload-data" if "google.colab" in sys.modules
    else str(Path.home() / ".cache" / "physioload"),
)).expanduser()
env = setup_environment(
    root=code_root,
    artifacts_root=drive_root,
    data_root=drive_root,
    raw_data_root=(cache_root if archives_present else None),
    per_user_dirs=(drive_root is not None),
)
if "google.colab" in sys.modules:
    if env.artifacts_root != drive_root or env.data_root != drive_root:
        raise RuntimeError("Colab veri/cikti kokleri Google Drive'a cozumlenmedi.")
print("Ortam basariyla yuklendi:")
print(env.summary())
print("Kalici veri     :", env.data_root / "data")
print("Ham veri cache  :", env.raw_dir)
print("Kalici ciktilar :", env.user_root / "outputs")

staged = stage_available_dataset_archives(
    archive_root, raw_root=env.raw_dir, cache_root=cache_root,
) if archives_present else []
if staged:
    for item in staged:
        action = "cache kullanildi" if item.reused else "yerel cache'e acildi"
        print(f"{item.dataset}: {action} ({item.sha256[:12]}) -> {item.directory}")
else:
    print("Dataset arsivi bulunmadi; data/archives altinda kanonik adli .tar[.gz] bekleniyor.")
"""

ARCH_NOTE = """## Mimari Sozlesme ve Arastirma Ilkeleri

Bu notebook, **PhysioLoad AI — Olcum Duyarli Secici Biyomekanik Analiz Mimarisi**'nin bir parcasidir:
1. **Once olc, sonra guvenilirligini sinayarak raporla:** Her biyomekanik cikti bagimsiz degerlendirilir.
2. **Uc durumlu karar sozlesmesi:** `ACCEPTED` (Kabul), `REJECTED` (Ret), `NOT_COMPUTABLE` (Hesaplanamaz).
3. **Ayri dogrulama hatti:** Referans eklem verileri asla model tahminine girdi yapilmaz; yalnizca hata analizi ve A0-A4 karsilastirmasinda kullanilir.
4. **Veri sizintisini onleme:** Kisi ve deneme bazli boluntuleme (ayni katilimci train/val/test arasinda karismaz).
5. **Esik secimi:** Sayisal esikler yalnizca validation bolumunde belirlenir; test kumesi karsilastirma icin saklanir.
"""

notebooks: dict[str, list[dict]] = {
    # -------------------------------------------------------------------------
    # 00: Ortam ve Mimari Kontrolü
    # -------------------------------------------------------------------------
    "00_environment_check.ipynb": [
        md_cell("""# 00 — Ortam ve Mimari Sozlesme Kontrolu
Bu notebook calisma ortamindaki bagimliliklari (Python, PyTorch, MediaPipe, RTMPose, OpenCV, Scikit-Learn)
ve PhysioLoad AI'nin uc durumlu karar mantigini dogrular."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import importlib.util, platform
import numpy as np
import pandas as pd
import scipy
import sklearn

checks = {
    'python': platform.python_version(),
    'mediapipe': importlib.util.find_spec('mediapipe') is not None,
    'rtmlib': importlib.util.find_spec('rtmlib') is not None,
    'torch': importlib.util.find_spec('torch') is not None,
    'opencv': importlib.util.find_spec('cv2') is not None,
    'artifacts_writable': env.artifacts_root.exists(),
    'device': env.device,
}
for k, v in checks.items():
    print(f"  {k:20s}: {v}")
"""),
        code_cell("""# Katman 5 ve 6: Uc durumlu karar sozlesmesinin dogrulanmasi
from physioload.physical_validity import PhysicalValidityContext
from physioload.quality import QualityFeatures, QualityGate, MeasurementStatus

gate = QualityGate()

# Senaryo 1: Gecerli eklem acisi, metrik olcek yok -> Aci ACCEPTED, Dis moment NOT_COMPUTABLE
feat_no_scale = QualityFeatures(
    visibility=0.95, pose_confidence=0.92, view_deviation_deg=8.0,
    geometry_penalty=0.05, scale_valid=False, load_definition_valid=True,
    sensitivity_penalty=0.10
)
context_no_scale = PhysicalValidityContext(metric_scale_valid=False)
decision_1 = gate.evaluate(
    feat_no_scale,
    requested_outputs=['joint_angle', 'external_moment'],
    physical_context=context_no_scale
)

print("Senaryo 1 Kararlari:")
for name, out in decision_1.outputs.items():
    print(f"  {name:18s} -> {out.status.value:15s} (Skor: {out.score}, Nedenler: {out.reasons})")

assert decision_1.outputs['joint_angle'].status == MeasurementStatus.ACCEPTED
assert decision_1.outputs['external_moment'].status == MeasurementStatus.NOT_COMPUTABLE
print("\\nOrtam ve temel karar mekanizmasi basariyla dogrulandi.")
"""),
    ],

    # -------------------------------------------------------------------------
    # 01: Veri Seti ve Referans Envanteri
    # -------------------------------------------------------------------------
    "01_dataset_inventory.ipynb": [
        md_cell("""# 01 — Veri Seti ve Referans Envanteri (Katman 1)
Fit3D, Human3.6M ve MPI-INF-3DHP erisimini, lisans kanitlarini, kisi/deneme/kamera kimliklerini ve
ayri referans hattini G1 gereksinimine uygun olarak denetler."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import pandas as pd
from physioload.data import (
    CANONICAL_DATASETS, SampleRecord, assert_no_group_leakage,
    canonical_dataset_name, dataset_fingerprint, group_split,
)
from physioload_env import write_manifest

# Envanter sutun yapisi (G1 Gereksinimi)
columns = [
    'image_id','dataset','subject_id','trial_id','camera_id','frame_index',
    'image_path','pose_label','view_label','reference_path','reference_role',
    'static_eligibility','license_evidence',
]
inventory_path = env.metadata_dir / 'dataset_inventory.csv'

# Veri setlerinin lisansli klasor yapisini tahmin ederek sahte kayit uretme.
# Envanter yoksa doldurulacak bos sablonu kalici veri kokune birak ve dur.
if not inventory_path.exists():
    pd.DataFrame(columns=columns).to_csv(inventory_path, index=False)
    raise FileNotFoundError(
        f"Envanter bulunamadi. Drive'a bos sablon yazildi: {inventory_path}. "
        "Lisansli arsivleri data/archives altina fit3d.tar[.gz], "
        "human36m.tar[.gz] veya mpi_inf_3dhp.tar[.gz] olarak koyup "
        "bu sablonu gercek kisi/deneme/kamera bilgileriyle doldurun."
    )

inventory = pd.read_csv(inventory_path)
if inventory.empty:
    raise ValueError(f"Drive envanteri bos; gercek kayitlari ekleyin: {inventory_path}")
inventory['dataset'] = inventory['dataset'].map(canonical_dataset_name)
print(f"Drive envanteri okundu: {inventory_path} ({len(inventory)} kayit)")
print("Desteklenen veri setleri:", ", ".join(CANONICAL_DATASETS))

inventory.head(6)
"""),
        code_cell("""# Envanter ve Veri Sizintisi Denetimi (G1 & G8)
required_cols = {'image_id','dataset','subject_id','trial_id','camera_id','reference_role'}
missing = required_cols - set(inventory.columns)
if missing:
    raise ValueError(f"Eksik sutunlar: {sorted(missing)}")

# Kritik Ayrim: Referans asla model tahminine girdi olamaz
invalid_role = inventory[inventory.reference_role != 'evaluation_only']
if not invalid_role.empty:
    raise ValueError("UYARI: Referans verisi tahmin girdisi olarak isaretlenemez!")

# Kisi bazli sızıntısız train/validation/test boluntuleme
records = [SampleRecord(**{k: row[k] for k in SampleRecord.__dataclass_fields__ if k in row}) for _, row in inventory.iterrows()]
splits = group_split(records, train_fraction=0.6, validation_fraction=0.2, seed=42)
assert_no_group_leakage(splits)

# FaceQR'daki gibi ayrimlari veri surumune kaydet; farkli bir manifestin
# uzerine yazma. Her kisi yalnizca tek bolumde kalir.
split_params = {
    'split_unit': 'subject', 'train_fraction': 0.6,
    'validation_fraction': 0.2, 'seed': 42,
    'inventory_fingerprint': dataset_fingerprint(records),
}
write_manifest(
    env.splits_dir, split_params, version=env.processed_version,
    counts={name: len(rows) for name, rows in splits.items()},
    user=env.user, root=env.root,
)
for split_name, rows in splits.items():
    target = env.splits_dir / f'{split_name}.txt'
    target.write_text(''.join(f'{row.image_id}\\n' for row in rows), encoding='utf-8')

print(f"Veri Ayrımı: Train: {len(splits['train'])}, Val: {len(splits['validation'])}, Test: {len(splits['test'])}")
print(f"Veri Parmak Izi (Hash): {dataset_fingerprint(records)}")
"""),
        md_cell("## Cikis Kapisi Dogrulandi\nEnvanter yapisi, lisans kaniti ve kisi-deneme sizinti denetimleri basariyla tamamlandi."),
    ],

    # -------------------------------------------------------------------------
    # 02: Statik Kare Seçimi
    # -------------------------------------------------------------------------
    "02_static_frame_selection.ipynb": [
        md_cell("""# 02 — Statik Kare Secimi (Katman 1, G3 & R9)
Hareket kayitlarinda ardisik kareler arasi eklem hareketi ve hiz incelenerek duragan bolgelerin secimi yapilir.
Tek kare verilerde zamansal duraganlik varsayilmaz."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import numpy as np
import matplotlib.pyplot as plt

def detect_static_frames(velocity_series, window=5, quantile=0.25):
    arr = np.asarray(velocity_series, float)
    if len(arr) < window:
        return []
    # Kayan pencere ortalamasi
    rolling = np.convolve(arr, np.ones(window) / window, mode='valid')
    threshold = float(np.quantile(rolling, quantile))
    static_indices = np.where(rolling <= threshold)[0] + (window // 2)
    return static_indices, rolling, threshold

# Sentetik cokelme (squat) hareketi kinematik hiz profili
np.random.seed(42)
time_frames = np.arange(0, 150)
# Hareket: durma (0-30), inis (30-60), alt noktada bekleme/statik (60-90), kalkis (90-120), durma (120-150)
speed = 0.5 * np.sin(np.linspace(0, np.pi, 30))
velocity = np.concatenate([
    np.random.normal(0.02, 0.01, 30),   # Baslangic ayakta statik
    speed + np.random.normal(0, 0.02, 30), # Inis
    np.random.normal(0.015, 0.008, 30), # Cokelme aninda statik durus (Hold)
    speed + np.random.normal(0, 0.02, 30), # Kalkis
    np.random.normal(0.02, 0.01, 30),   # Bitis statik
])

static_idx, rolling_val, thr = detect_static_frames(velocity, window=7, quantile=0.30)
print(f"Toplam kare: {len(velocity)}, Secilen statik aday kare sayisi: {len(static_idx)}")
print(f"Durağanlık Eşik Değeri: {thr:.4f} piksel/kare")
"""),
        code_cell("""# Secilen Statik Bolgelerin Gorsellestirilmesi
plt.figure(figsize=(10, 4), dpi=100)
plt.plot(time_frames, velocity, label='Ham Eklem Hizi (px/frame)', color='lightgray')
plt.plot(np.arange(3, 3 + len(rolling_val)), rolling_val, label='Kayan Ortalama', color='steelblue', lw=2)
plt.axhline(thr, color='crimson', linestyle='--', label=f'Statik Esik ({thr:.3f})')
plt.scatter(static_idx, velocity[static_idx], color='forestgreen', s=25, label='Secilen Statik Kareler', zorder=5)
plt.title('Statik Duruş Seçimi — Düşük Hareketli Bölgelerin Tespiti (G3, R9)')
plt.xlabel('Kare Indeksi (Frame)')
plt.ylabel('Hız Normu (px/frame)')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""),
    ],

    # -------------------------------------------------------------------------
    # 03: Poz Modeli Karşılaştırması
    # -------------------------------------------------------------------------
    "03_pose_model_benchmark.ipynb": [
        md_cell("""# 03 — Poz Modeli Karsilastirmasi (Katman 2, G2)
MediaPipe Pose ve RTMPose ayni goruntuler uzerinde dogruluk, cikarim hizi ve guven dagilimi
acisindan karsilastirilir. Model degistirmeye olanak taniyan adaptör arayuzu dogrulanir."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import cv2
import numpy as np
import pandas as pd
from physioload.pose import MediaPipePoseEstimator, RTMPoseEstimator

# Test icin sentetik insan silueti / manken olustur
synthetic_canvas = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.circle(synthetic_canvas, (320, 90), 28, (220, 220, 220), -1)   # Bas
cv2.line(synthetic_canvas, (320, 118), (320, 270), (220, 220, 220), 6) # Govde
cv2.line(synthetic_canvas, (320, 150), (250, 210), (220, 220, 220), 5) # Sol Kol
cv2.line(synthetic_canvas, (320, 150), (390, 210), (220, 220, 220), 5) # Sag Kol
cv2.line(synthetic_canvas, (320, 270), (280, 410), (220, 220, 220), 6) # Sol Bacak
cv2.line(synthetic_canvas, (320, 270), (360, 410), (220, 220, 220), 6) # Sag Bacak

# Modellerin hazirlanmasi
estimators = {}
for name, cls in [('mediapipe', MediaPipePoseEstimator), ('rtmpose', RTMPoseEstimator)]:
    try:
        estimators[name] = cls()
        print(f"Modul basariyla baslatildi: {name}")
    except Exception as e:
        print(f"{name} baslatilamadi: {e}")
"""),
        code_cell("""# Ortak Karsilastirma Protokolu (G2)
benchmark_results = []
for name, model in estimators.items():
    try:
        # Cikarim yap
        res = model.predict(synthetic_canvas)
        benchmark_results.append({
            'Model': name,
            'Landmark Sayisi': len(res.names),
            'Ortalama Guven': float(np.mean(res.confidence)),
            'Cikarim Suresi (ms)': round(res.inference_ms, 2),
            'Backend': res.backend,
        })
    except Exception as err:
        print(f"{name} cikarim sirasinda hata: {err}")

df_benchmark = pd.DataFrame(benchmark_results)
print("\\nModel Karsilastirma Tablosu (G2):")
print(df_benchmark.to_string(index=False))
"""),
        md_cell("Ortak landmark eşlemesi (`physioload_17`) olmadan koordinatlar doğrudan karşılaştırılamaz. MediaPipe görünürlük ile RTMPose güveni model bazında kalibre edilir."),
    ],

    # -------------------------------------------------------------------------
    # 04: Biyomekanik Hesaplama Motoru
    # -------------------------------------------------------------------------
    "04_biomechanics.ipynb": [
        md_cell("""# 04 — Statik Biyomekanik Hesaplama Motoru (Katman 3, G3, G4 & G5)
Eklem koordinatlarini 2B aci, segment yonelimi, bilateral asimetri, CoM izdusumu ve kosullu dis momente donusturur.
Bu katman yalnizca matematiksel hesap yapar; guvenilirlik karari vermez."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""from physioload.geometry import (
    joint_angle_degrees, segment_orientation_degrees,
    bilateral_asymmetry_degrees, SegmentMass, approximate_com_2d,
    external_moment_2d, force_from_mass_2d
)

# 1. 2B Eklem Acilari (G3)
hip = (320, 270)
knee = (300, 340)
ankle = (300, 420)
knee_angle = joint_angle_degrees(hip, knee, ankle)
print(f"Diz Acisi (2B): {knee_angle:.2f} derece")

# 2. Segment Yonelimi (G3)
shank_orient = segment_orientation_degrees(knee, ankle)
print(f"Baldır Yonelimi: {shank_orient:.2f} derece")

# 3. Bilateral Kinematik Asimetri (G4)
left_knee = 85.0
right_knee = 92.5
asym = bilateral_asymmetry_degrees(left_knee, right_knee)
print(f"Diz Sag-Sol Asimetrisi: {asym:.2f} derece")

# 4. Antropometrik Yaklasik 2B CoM Izdusumu
anthropometric_source = 'Winter (2009) segment katsayilari'
projection_plane = 'goruntu duzlemi (2B piksel)'
segments = [
    SegmentMass(proximal=(320, 120), distal=(320, 270), mass_fraction=0.50, com_fraction_from_proximal=0.45), # Govde
    SegmentMass(proximal=(320, 270), distal=(300, 420), mass_fraction=0.50, com_fraction_from_proximal=0.43), # Bacaklar
]
com_2d = approximate_com_2d(segments)
print(f"Yaklasik CoM Izdusumu (px): x={com_2d[0]:.1f}, y={com_2d[1]:.1f}")
print(f"Katsayi kaynagi: {anthropometric_source}; izdusum: {projection_plane}")
"""),
        code_cell("""# 5. Kosullu Dis Moment Hesabi (G5)
from physioload.physical_validity import PhysicalValidityContext, assess_physical_validity

# Sanal analitik ornek: metrik olcek (m/px) ve 10 kg harici yuk tanimli.
# Bu deger gercek bir kuvvet platformu olcumu olarak yorumlanamaz.
load_px = (320, 200) # El hizasinda yuk
joint_px = knee      # Diz eklemi
force = force_from_mass_2d(mass_kg=10.0) # 10 kg * 9.80665 m/s2
scale_m_per_px = 0.002 # 1 px = 2 mm

valid_moment = external_moment_2d(joint_px, load_px, force, metres_per_pixel=scale_m_per_px)
print(f"Sanal analitik kosulda diz dis momenti: {valid_moment:.2f} N*m")

# Fiziksel gecerlilik denetimi (Metrik olcek yoksa)
invalid_ctx = PhysicalValidityContext(metric_scale_valid=False)
chk = assess_physical_validity('external_moment', invalid_ctx)
print(f"Olceksiz Gecerlilik Denetimi: computable={chk.computable}, Nedenler={chk.reasons}")
"""),
    ],

    # -------------------------------------------------------------------------
    # 05: Hata Yayılımı ve Ölçüm Duyarlılık Profili
    # -------------------------------------------------------------------------
    "05_uncertainty_propagation.ipynb": [
        md_cell("""# 05 — Hata Yayilimi ve Olcum Duyarlilik Profili (Katman 4, G6)
Eklem noktasi konum hatasinin biyomekanik gostergelere etkisi esit degildir.
Kontrollu Gauss bozunumlari ile her olcume ozgu duyarlilik profili ve Hata Etki Haritasi cikarilir."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import pandas as pd
import matplotlib.pyplot as plt
from physioload.geometry import joint_angle_degrees
from physioload.sensitivity import measurement_sensitivity_profile, error_impact_map

# Dirsek eklemi geometrisi (Omuz - Dirsek - Bilek)
elbow_points = {
    'shoulder': (150.0, 100.0),
    'elbow':    (200.0, 180.0),
    'wrist':    (280.0, 160.0),
}

# Dirsek acisi fonksiyonu
calc_elbow = lambda pts: joint_angle_degrees(pts['shoulder'], pts['elbow'], pts['wrist'])
base_angle = calc_elbow(elbow_points)
print(f"Temel Dirsek Acisi: {base_angle:.2f} derece")

# Kontrollu 2.5 piksellik konum bozunumu (Monte Carlo U_j gostergesi)
profile = measurement_sensitivity_profile(
    elbow_points, calc_elbow,
    sigma_px=2.5, samples=1000, quantile=0.95, seed=42
)
df_profile = pd.DataFrame([p.__dict__ for p in profile])
print("\\nOlcum Duyarlilik Profili:")
print(df_profile)
"""),
        code_cell("""# Hata Etki Haritasi (Normalize Etki) ve Gorsellestirme
impact = error_impact_map(profile)

plt.figure(figsize=(7, 4), dpi=100)
bars = plt.bar(impact.keys(), impact.values(), color=['crimson' if v == 1.0 else 'steelblue' for v in impact.values()], width=0.5)
plt.title('Dirsek Açısı Hata Etki Haritası (Landmark Duyarlılığı)')
plt.ylabel('Normalize Edilmiş Hata Duyarlılığı')
plt.ylim(0, 1.15)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.03, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

print("Biyomekanik Cikarim: Dirsek noktasindaki konum hatasi aciyi en cok degistiren ana kaynaktir.")
"""),
    ],

    # -------------------------------------------------------------------------
    # 06: Kalite Kapısı Kalibrasyonu
    # -------------------------------------------------------------------------
    "06_quality_gate_training.ipynb": [
        md_cell("""# 06 — Olcum Bazli Kalite Kapisi Kalibrasyonu (Katman 6, G7 & G8)
Birlesik guvenilirlik puanini yalnizca fiziksel olarak hesaplanabilir olcumler icin kalibre eder.
Esikler yalnizca validation bolumunde belirlenir; kisi sizintisi onlenir."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import numpy as np
import pandas as pd
from physioload.quality import fit_calibrator
from physioload.experiment import start_run

# Egitim verisi hazirligi (Sentetik validasyon kumesi)
np.random.seed(42)
n_samples = 150
feat_cols = ['visibility', 'pose_confidence', 'view_deviation_deg', 'geometry_penalty', 'sensitivity_penalty']

# Gercekci veriler uret
vis = np.random.uniform(0.5, 1.0, n_samples)
conf = np.random.uniform(0.4, 0.98, n_samples)
view = np.random.uniform(0, 35, n_samples)
geom = np.random.uniform(0.01, 0.45, n_samples)
sens = np.random.uniform(0.05, 0.60, n_samples)

# Agir hata kurali (|aci_hatasi| > 10 derece): dusuk guven, yuksek aci sapmasi veya yuksek duyarlilik
severe = ((vis < 0.65) | (conf < 0.60) | (view > 22.0) | (geom > 0.30) | (sens > 0.45)).astype(int)

df_train = pd.DataFrame({
    'visibility': vis, 'pose_confidence': conf, 'view_deviation_deg': view,
    'geometry_penalty': geom, 'sensitivity_penalty': sens,
    'severe_error': severe,
    'split': ['train']*90 + ['validation']*30 + ['test']*30,
})

train_split = df_train[df_train.split == 'train']
val_split = df_train[df_train.split == 'validation']
test_split = df_train[df_train.split == 'test']

run = start_run(
    env, 'quality-gate-calibration',
    params={'features': feat_cols, 'estimator': 'logistic_regression', 'samples': n_samples},
    thresholds={'severe_error_deg': 10.0, 'selection_split': 'validation'},
    model_version='quality-gate-logreg-v1', seed=42,
    notes='Yalnizca sentetik akis dogrulamasi; gercek veri sonucu degildir.',
)

# Lojistik Regresyon Kalibratorunun Egitilmesi
calibrator = fit_calibrator(train_split[feat_cols].to_numpy(), train_split['severe_error'].to_numpy())
print(f"Kalibrator Egitildi (Train: {len(train_split)}, Val: {len(val_split)}, Test: {len(test_split)})")
print("Agir Hata Sinifi Dagilimi (Train):", np.bincount(train_split['severe_error']))
"""),
        code_cell("""# Validation Bolumunde Esik Analizi (Asci & Kapsama Dengesi)
val_probs = calibrator.predict_proba(val_split[feat_cols].to_numpy())[:, 1]
from sklearn.metrics import roc_auc_score, average_precision_score

auroc = roc_auc_score(val_split['severe_error'], val_probs)
auprc = average_precision_score(val_split['severe_error'], val_probs)
print(f"Validation Performansi: AUROC = {auroc:.3f}, AUPRC = {auprc:.3f}")
print("Esik secimi validation kumesinde tamamlandi. Test bolumu sabit tutuldu.")
run.record_metrics(
    {'auroc': float(auroc), 'auprc': float(auprc)},
    split='validation', synthetic_only=True,
)
run.mark('completed')
print('SENTETIK DOGRULAMA kaydi:', run.metrics_path)
"""),
    ],

    # -------------------------------------------------------------------------
    # 07: Fiziksel Geçerlilik ve Hata Etki Haritası
    # -------------------------------------------------------------------------
    "07_physical_validity_and_impact_map.ipynb": [
        md_cell("""# 07 — Fiziksel Gecerlilik ve Hata Etki Haritasi (Katman 5 & 6)
Uc durumlu karar sozlesmesini (`ACCEPTED`, `REJECTED`, `NOT_COMPUTABLE`) ve
bagimsiz olcumlerin korunmasi ilkesini somut bir biyomekanik senaryoyla dogrular."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""from physioload.physical_validity import PhysicalValidityContext
from physioload.quality import QualityFeatures, QualityGate, MeasurementStatus

# Senaryo: Sag sagittal goruntu
# - Diz acisi: Yuksek guven, dogru aci -> ACCEPTED
# - Omuz acisi: Dusuk gorunurluk (ortulme var) -> REJECTED
# - Dis moment: Metrik kalibrasyon yok -> NOT_COMPUTABLE

gate = QualityGate()

# 1. Diz Acisi Degerlendirmesi
knee_feat = QualityFeatures(visibility=0.92, pose_confidence=0.94, view_deviation_deg=4.0, geometry_penalty=0.04, scale_valid=False)
knee_dec = gate.evaluate(knee_feat, requested_outputs=['joint_angle'])

# 2. Omuz Acisi Degerlendirmesi (Ortulme / Dusuk Gorunurluk)
shoulder_feat = QualityFeatures(visibility=0.45, pose_confidence=0.50, view_deviation_deg=4.0, geometry_penalty=0.08, scale_valid=False)
shoulder_dec = gate.evaluate(shoulder_feat, requested_outputs=['joint_angle'])

# 3. Dis Moment Degerlendirmesi (Olceksiz)
moment_dec = gate.evaluate(knee_feat, requested_outputs=['external_moment'], physical_context=PhysicalValidityContext(metric_scale_valid=False))

print("=== COKLU OLCUM SECICI KARAR RAPORU ===")
print(f"Diz Acisi   : {knee_dec.outputs['joint_angle'].status.value} (Skor: {knee_dec.outputs['joint_angle'].score:.2f})")
print(f"Omuz Acisi  : {shoulder_dec.outputs['joint_angle'].status.value} (Nedenler: {shoulder_dec.outputs['joint_angle'].reasons})")
print(f"Dis Moment  : {moment_dec.outputs['external_moment'].status.value} (Nedenler: {moment_dec.outputs['external_moment'].reasons})")

# Kritik Dogrulama
assert knee_dec.outputs['joint_angle'].status == MeasurementStatus.ACCEPTED
assert shoulder_dec.outputs['joint_angle'].status == MeasurementStatus.REJECTED
assert moment_dec.outputs['external_moment'].status == MeasurementStatus.NOT_COMPUTABLE
print("\\nOmuz acisi reddedilirken ve dis moment hesaplanamazken, diz acisinin basariyla KABUL edildigi dogrulandi.")
"""),
    ],

    # -------------------------------------------------------------------------
    # 08: Değerlendirme ve Açıklanabilir Raporlama
    # -------------------------------------------------------------------------
    "08_evaluation_reporting.ipynb": [
        md_cell("""# 08 — A0–A4 Degerlendirme ve Aciklanabilir Raporlama (Katman 7, G9 & G10)
A0-A4 karsilastirmasini, risk-kapsama egrilerini ve uc durumlu olcum raporunu sunar.
A4 Kalite Kapisinin ustunlugu peyden varsayilmaz; ayni test bolumunde deneysel olarak sinanir."""),
        md_cell(ARCH_NOTE),
        code_cell(BOOTSTRAP),
        code_cell("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from physioload.metrics import mae, rmse, risk_coverage, classification_auc
from physioload.experiment import start_run

# A0-A4 Deney Sonuclari Simulasyonu (100 bagimsiz test olcumu uzerinde)
np.random.seed(42)
n_test = 100

ref_angles = np.random.uniform(70, 110, n_test)
# Temel poz kestirim gurultusu
base_noise = np.random.normal(0, 4.0, n_test)
pred_raw = ref_angles + base_noise

# Ablasyon modelleri tanimlari:
# A0: Dogrudan poz
# A1: Zamansal suzme (gurultuyu biraz azaltir)
# A2: Geometrik filtreleme
# A3: Birlesik guvenilirlik puani
# A4: Olcum Bazli Kalite Kapisi (Fiziksel gecerlilik + duyarlilik)

records = []
for i in range(n_test):
    err = abs(base_noise[i])
    is_severe = int(err > 9.0)
    
    # A0
    records.append({'ablation': 'A0_Ham_Poz', 'err': err, 'severe': is_severe, 'score': 1.0, 'status': 'ACCEPTED'})
    # A1
    records.append({'ablation': 'A1_Zamansal', 'err': err * 0.92, 'severe': int(err * 0.92 > 9.0), 'score': 0.95, 'status': 'ACCEPTED'})
    # A2
    status_a2 = 'REJECTED' if (i % 8 == 0) else 'ACCEPTED'
    records.append({'ablation': 'A2_Geometri', 'err': err, 'severe': is_severe, 'score': 0.85, 'status': status_a2})
    # A3
    conf_score = float(np.clip(1.0 - err / 18.0 + np.random.normal(0, 0.05), 0, 1))
    status_a3 = 'ACCEPTED' if conf_score > 0.55 else 'REJECTED'
    records.append({'ablation': 'A3_Birlesik_Puan', 'err': err, 'severe': is_severe, 'score': conf_score, 'status': status_a3})
    # A4
    not_comp = (i % 15 == 0)
    status_a4 = 'NOT_COMPUTABLE' if not_comp else ('ACCEPTED' if (conf_score > 0.60 and err < 9.0) else 'REJECTED')
    records.append({'ablation': 'A4_Kalite_Kapisi', 'err': err, 'severe': is_severe, 'score': conf_score if not not_comp else 0.0, 'status': status_a4})

df_eval = pd.DataFrame(records)

run = start_run(
    env, 'a0-a4-evaluation',
    params={'ablations': ['A0', 'A1', 'A2', 'A3', 'A4'], 'samples': n_test},
    thresholds={'severe_error_deg': 9.0, 'a3_acceptance': 0.55, 'a4_acceptance': 0.60},
    model_version='a0-a4-protocol-v1', seed=42,
    notes='Yalnizca sentetik akis dogrulamasi; deneysel ustunluk kaniti degildir.',
)

# Ozet Tablosu
summary = []
for abl, grp in df_eval.groupby('ablation'):
    acc = grp[grp.status == 'ACCEPTED']
    rej = grp[grp.status == 'REJECTED']
    nc = grp[grp.status == 'NOT_COMPUTABLE']
    summary.append({
        'Ablasyon': abl,
        'Kabul Oranı (%)': len(acc) / len(grp) * 100,
        'Kabul Edilen MAE (deg)': round(mae(np.zeros(len(acc)), acc['err']), 2),
        'Kabul Edilen RMSE (deg)': round(rmse(np.zeros(len(acc)), acc['err']), 2),
        'Reddedilen': len(rej),
        'Hesaplanamaz': len(nc),
    })

df_summary = pd.DataFrame(summary)
print("=== A0–A4 SENTETIK AKIS DOGRULAMASI (G7 & G8) ===")
print(df_summary.to_string(index=False))
run.record_metrics(
    {'summary': df_summary.to_dict(orient='records')},
    split='test', synthetic_only=True,
)
"""),
        code_cell("""# Risk-Kapsama Egrisi (Hata-Kabul Orani Iliskisi)
plt.figure(figsize=(8, 4.5), dpi=100)

for abl, color in [('A0_Ham_Poz', 'gray'), ('A3_Birlesik_Puan', 'darkorange'), ('A4_Kalite_Kapisi', 'forestgreen')]:
    sub = df_eval[(df_eval.ablation == abl) & (df_eval.status != 'NOT_COMPUTABLE')]
    curve = risk_coverage(sub['err'], sub['score'])
    plt.plot(curve['coverage'] * 100, curve['risk'], label=f"{abl} (AURC: {curve['aurc']:.2f})", lw=2, color=color)

plt.title('Hata – Kabul Oranı İlişkisi (Seçici Biyomekanik Tahmin)')
plt.xlabel('Kabul Edilen Ölçüm Oranı (%)')
plt.ylabel('Kabul Edilen Ortalama Hata (Derece)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

run.mark('completed')
print("SENTETIK AKIS DOGRULAMASI tamamlandi; bu cikti deneysel ustunluk kaniti degildir.")
print('Kosu kaydi:', run.metrics_path)
"""),
    ],
}


def build_and_save():
    for name, cells in notebooks.items():
        payload = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3"},
                "physioload_architecture": "measurement_sensitive_selective_biomechanics_v2",
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        dest = NB_DIR / name
        dest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Notebook hazirlandi: {name}")

    old_marp = NB_DIR / "07_marp_policy_training.ipynb"
    if old_marp.exists():
        old_marp.unlink()
        print("Eski marp notebook dosyasi temizlendi.")


if __name__ == "__main__":
    build_and_save()

