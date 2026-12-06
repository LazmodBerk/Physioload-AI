"""Build the real-data PhysioLoad AI notebook pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "id": hashlib.sha1(text.encode()).hexdigest()[:8], "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "id": hashlib.sha1(text.encode()).hexdigest()[:8], "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


BOOTSTRAP = r'''# Ortak ortam kurulumu: kod runtime'da, veri ve çıktılar kalıcı Drive alanında.
import importlib, importlib.util, os, subprocess, sys
from pathlib import Path

if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    drive_project = Path("/content/drive/MyDrive") / os.environ.get("PHYSIOLOAD_DRIVE_PROJECT", "PhysioLoad_AI_Project")
    os.environ.setdefault("PHYSIOLOAD_DATA_ROOT", str(drive_project))
    os.environ.setdefault("PHYSIOLOAD_ARTIFACTS_ROOT", str(drive_project))
else:
    drive_project = None

repo_url = os.environ.get(
    "PHYSIOLOAD_REPO_URL",
    "https://github.com/LazmodBerk/Physioload-AI.git",
).strip()
repo_branch = os.environ.get("PHYSIOLOAD_REPO_BRANCH", "develop").strip()
colab_checkout = Path("/content/physioload-ai")
drive_archive_folder_url = os.environ.get(
    "PHYSIOLOAD_DRIVE_ARCHIVE_FOLDER_URL",
    "https://drive.google.com/drive/u/0/folders/1_Gps_is5N1IlNrHQI0mx3fGi0o5tKhTh",
).strip()

if "google.colab" in sys.modules:
    if not repo_url:
        raise RuntimeError("PHYSIOLOAD_REPO_URL boş olamaz.")
    if not repo_branch:
        raise RuntimeError("PHYSIOLOAD_REPO_BRANCH boş olamaz.")
    if (colab_checkout / ".git").is_dir():
        subprocess.run(
            ["git", "-C", str(colab_checkout), "remote", "set-url", "origin", repo_url],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(colab_checkout), "fetch", "--depth", "1", "origin", repo_branch],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(colab_checkout), "reset", "--hard", "FETCH_HEAD"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(colab_checkout), "clean", "-fdq"],
            check=True,
        )
    elif colab_checkout.exists():
        raise RuntimeError(
            f"{colab_checkout} var fakat Git deposu değil; yolu temizleyin veya "
            "PHYSIOLOAD_REPO_URL/PHYSIOLOAD_REPO_BRANCH ayarlarını doğrulayın."
        )
    else:
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--branch", repo_branch,
                "--single-branch", repo_url, str(colab_checkout),
            ],
            check=True,
        )

here = Path.cwd().resolve()
candidates = [colab_checkout, here, *here.parents]
code_root = next((p for p in candidates if (p / "physioload_env.py").exists()), None)
if code_root is None:
    raise FileNotFoundError(
        "physioload_env.py bulunamadı; GitHub checkout ve yerel proje yolu denetlendi."
    )
if str(code_root) not in sys.path:
    sys.path.insert(0, str(code_root))

if "google.colab" in sys.modules:
    colab_packages = {
        "mediapipe": "mediapipe==0.10.35",
        "rtmlib": "rtmlib==0.0.16",
        "onnxruntime": "onnxruntime==1.32.0",
    }
    missing_packages = [
        package
        for import_name, package in colab_packages.items()
        if importlib.util.find_spec(import_name) is None
    ]
    if missing_packages:
        print("Colab poz bağımlılıkları kuruluyor:", ", ".join(missing_packages))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--disable-pip-version-check",
                *missing_packages,
            ],
            check=True,
        )
        importlib.invalidate_caches()

# Git checkout'u runtime diskinde güncellendiğinde kernel eski modül nesnelerini
# bellekte tutabilir. Yeni eklenen adların görünmesi için proje modüllerini
# yeniden yüklemeye zorla; veri ve çıktı nesneleri henüz oluşturulmadı.
for module_name in [
    name
    for name in sys.modules
    if name == "physioload_env"
    or name == "physioload"
    or name.startswith("physioload.")
]:
    del sys.modules[module_name]
importlib.invalidate_caches()

from physioload.data_archives import discover_dataset_archives
from physioload_env import setup_environment
cache_root = Path(os.environ.get(
    "PHYSIOLOAD_DATA_CACHE",
    "/content/physioload-data" if "google.colab" in sys.modules else str(Path.home() / ".cache" / "physioload"),
)).expanduser().resolve()
default_archive_root = (
    cache_root / "archives"
    if "google.colab" in sys.modules
    else code_root / "data" / "archives"
)
archive_root = Path(os.environ.get(
    "PHYSIOLOAD_DATASET_ARCHIVE_ROOT",
    str(default_archive_root),
)).expanduser().resolve()
env = setup_environment(root=code_root, raw_data_root=cache_root)
prediction_dir = env.predictions_dir / env.processed_version
metric_dir = env.metrics_dir / env.processed_version
calibrator_dir = env.calibrators_dir / env.processed_version
report_dir = env.reports_dir / env.processed_version
figure_dir = env.figures_dir / env.processed_version
interim_version_dir = env.interim_dir / env.processed_version
for directory in (prediction_dir, metric_dir, calibrator_dir, report_dir, figure_dir, interim_version_dir):
    directory.mkdir(parents=True, exist_ok=True)
print(env.summary())
'''

CONTRACT = """## Deney sözleşmesi

- Aktif veri kümeleri **Fit3D** ve **MPI-INF-3DHP**'dir. Human3.6M erişim izni alınana kadar kapsam dışıdır.
- Referans 2B/3B noktalar yalnız değerlendirmede kullanılır; poz modeline girdi olamaz.
- Aynı kişi ve deneme train/validation/test bölümleri arasında karışamaz.
- Eşikler yalnız validation bölümünde seçilir; test yalnız dondurulmuş son değerlendirmedir.
- Dış moment için doğrulanmış metrik ölçek, yük büyüklüğü, uygulama noktası ve yönü zorunludur.
- Yaklaşık CoM, Winter (2009) katsayı kaynağı ve görüntü izdüşüm düzlemiyle kaydedilir.
- Her çıktı bağımsız olarak `ACCEPTED`, `REJECTED` veya `NOT_COMPUTABLE` olur.
"""


notebooks = {
"00_environment_check.ipynb": [
md("# 00 — Ortam, Drive ve bilimsel sözleşme kontrolü\nGerçek veri hattının bağımlılıklarını ve veri kapsamını doğrular."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import importlib.util, platform
from physioload.dataset_sources import ARCHIVE_SPECS
from physioload.data_archives import discover_dataset_archives
required = ["numpy", "pandas", "scipy", "sklearn", "cv2", "mediapipe", "rtmlib", "onnxruntime", "joblib"]
checks = {name: importlib.util.find_spec(name) is not None for name in required}
checks["python"] = platform.python_version()
checks["processed_version"] = env.processed_version
print(checks)
missing = [name for name in required if not checks[name]]
if missing:
    raise RuntimeError(
        f"Otomatik kurulumdan sonra eksik bağımlılıklar: {missing}. "
        "Kurulum çıktısını kontrol edip runtime'ı yeniden başlatın."
    )

archives = discover_dataset_archives(archive_root)
for spec in ARCHIVE_SPECS:
    key = "fit3d" if spec.dataset == "Fit3D" else "mpi_inf_3dhp"
    print(
        spec.dataset,
        archives.get(key, f"01 notebooku Drive klasöründen yerel cache'e indirecek: {drive_archive_folder_url}"),
    )
'''),
code(r'''from physioload.physical_validity import PhysicalValidityContext
from physioload.quality import QualityFeatures, QualityGate, MeasurementStatus
features = QualityFeatures(0.95, 0.93, 6.0, 0.04, False, False, 0.10)
decision = QualityGate().evaluate(features, requested_outputs=["joint_angle", "external_moment"], physical_context=PhysicalValidityContext(metric_scale_valid=False))
assert decision.outputs["joint_angle"].status is MeasurementStatus.ACCEPTED
assert decision.outputs["external_moment"].status is MeasurementStatus.NOT_COMPUTABLE
print(decision)
''')],

"01_dataset_inventory.ipynb": [
md("# 01 — Lisanslı arşiv doğrulama, çıkarma ve sızıntısız envanter\nDrive arşivlerini doğrular; açık onayla güvenli biçimde çıkarır ve gerçek medya envanteri oluşturur."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import pandas as pd
from physioload.dataset_sources import ARCHIVE_SPECS, verify_archive, build_media_inventory
from physioload.data_archives import discover_dataset_archives, stage_dataset_archive
from physioload.drive_archives import locate_mounted_drive_archives

dataset_keys = {"Fit3D": "fit3d", "MPI-INF-3DHP": "mpi_inf_3dhp"}
versioned_raw_root = env.raw_dir / env.processed_version
raw_roots = {"Fit3D": versioned_raw_root / "fit3d", "MPI-INF-3DHP": versioned_raw_root / "mpi_inf_3dhp"}
raw_ready = all(root.exists() and any(root.rglob("*")) for root in raw_roots.values())
stage_default = "1" if "google.colab" in sys.modules else "0"
stage_requested = os.environ.get("PHYSIOLOAD_STAGE_AND_EXTRACT", stage_default) == "1"

if raw_ready:
    print("Yerel çıkarılmış veri yeniden kullanılıyor:", versioned_raw_root)
else:
    archives = discover_dataset_archives(archive_root)
    missing = [dataset for dataset, key in dataset_keys.items() if key not in archives]
    if missing and "google.colab" in sys.modules:
        mounted_roots = [
            drive_project,
            Path("/content/drive/MyDrive"),
            Path("/content/drive/Shareddrives"),
            Path("/content/drive/Shared drives"),
        ]
        mounted = locate_mounted_drive_archives(mounted_roots, max_depth=4)
        archives.update({
            "fit3d": mounted.get("Fit3D"),
            "mpi_inf_3dhp": mounted.get("MPI-INF-3DHP"),
        })
        archives = {key: path for key, path in archives.items() if path is not None}
        missing = [dataset for dataset, key in dataset_keys.items() if key not in archives]
    if missing:
        raise FileNotFoundError(
            f"Bağlı Drive içinde arşivler bulunamadı: {missing}. Verilen Drive "
            "klasörünü My Drive'a kısayol olarak ekleyin veya "
            "PHYSIOLOAD_DATASET_ARCHIVE_ROOT ayarını doğrulayın."
        )
    verified = {
        spec.dataset: verify_archive(archives[dataset_keys[spec.dataset]], spec)
        for spec in ARCHIVE_SPECS
    }
    print(pd.DataFrame(verified.values())[["dataset", "filename", "verified_size", "path"]])
    if not stage_requested:
        raise RuntimeError("Yerel kopya+çıkarma için PHYSIOLOAD_STAGE_AND_EXTRACT=1 ayarlayın.")
    delete_local_archives = os.environ.get(
        "PHYSIOLOAD_DELETE_LOCAL_ARCHIVES_AFTER_EXTRACT",
        "1" if "google.colab" in sys.modules else "0",
    ) == "1"
    staged = [
        stage_dataset_archive(
            archives[dataset_keys[spec.dataset]],
            dataset=dataset_keys[spec.dataset],
            raw_root=versioned_raw_root,
            cache_root=cache_root,
            delete_local_archive_after_extract=delete_local_archives,
        )
        for spec in ARCHIVE_SPECS
    ]
    for item in staged:
        print(item.dataset, "yerel cache hazır", item.directory, item.sha256[:12], "reused=", item.reused)
print("Yerel veri kökü:",versioned_raw_root)
'''),
code(r'''import json, numpy as np
from physioload.data import SampleRecord, assert_no_group_leakage, dataset_fingerprint, group_split
from physioload_env import write_manifest

license_evidence = os.environ.get("PHYSIOLOAD_LICENSE_EVIDENCE", "").strip()
if not license_evidence:
    access_record=code_root/"configs"/"dataset_access.v2.json"
    if not access_record.is_file():
        raise RuntimeError("PHYSIOLOAD_LICENSE_EVIDENCE veya configs/dataset_access.v2.json gereklidir.")
    license_evidence=str(access_record)
rows = []
for dataset, root in raw_roots.items():
    rows.extend(build_media_inventory(dataset, root, license_evidence=license_evidence))
inventory = pd.DataFrame(rows)
if inventory.empty or inventory.subject_id.eq("unknown_subject").any():
    raise ValueError("Envanter boş veya çözümlenemeyen subject_id içeriyor; veri yerleşimini kontrol edin.")
if not inventory.image_path.map(Path).map(Path.exists).all():
    raise FileNotFoundError("Envanterde var olmayan medya yolu bulundu.")
pose_map_path=os.environ.get("PHYSIOLOAD_POSE_LABEL_MAP","").strip()
pose_map=json.loads(Path(pose_map_path).read_text(encoding="utf-8")) if pose_map_path else {}
inventory["pose_label"]=[pose_map.get(image_id,pose_map.get(trial_id,pose_label))
                         for image_id,trial_id,pose_label in zip(inventory.image_id,inventory.trial_id,inventory.pose_label)]
unknown_pose=inventory.pose_label.fillna("unknown").str.lower().isin({"","unknown","unknown_pose","none","nan"})
if unknown_pose.any():
    print(
        "BİLGİ: Semantik duruş etiketi eksik. 03 notebooku seçilmiş gerçek "
        "kareleri normalize landmark geometrisinden üç adsız gruba ayıracaktır."
    )
view_map_path=os.environ.get("PHYSIOLOAD_CAMERA_VIEW_MAP","").strip()
view_map=json.loads(Path(view_map_path).read_text(encoding="utf-8")) if view_map_path else {}
inventory["view_deviation_deg"]=[view_map.get(f"{dataset}::{camera}",np.nan) for dataset,camera in zip(inventory.dataset,inventory.camera_id)]
if inventory.view_deviation_deg.isna().any():
    print("UYARI: Kamera düzlemi sapması eksik. Kalite Kapısı öncesi PHYSIOLOAD_CAMERA_VIEW_MAP tamamlanmalıdır.")

records = [SampleRecord(**{k: row[k] for k in SampleRecord.__dataclass_fields__ if k in row and pd.notna(row[k])}) for row in inventory.to_dict("records")]
splits = group_split(records, train_fraction=0.70, validation_fraction=0.15, seed=42)
assert_no_group_leakage(splits)
split_by_id = {record.image_id: split for split, items in splits.items() for record in items}
inventory["split"] = inventory.image_id.map(split_by_id)

params = {"datasets": ["Fit3D", "MPI-INF-3DHP"], "split_unit": "subject", "train_fraction": 0.70,
          "validation_fraction": 0.15, "seed": 42, "inventory_fingerprint": dataset_fingerprint(records)}
write_manifest(env.splits_dir, params, version=env.processed_version,
               counts={name: len(items) for name, items in splits.items()}, user=env.user, root=env.root)
metadata_version_dir=env.metadata_dir/env.processed_version
metadata_version_dir.mkdir(parents=True, exist_ok=True)
inventory.to_csv(metadata_version_dir / "dataset_inventory.csv", index=False)
for name, items in splits.items():
    (env.splits_dir / f"{name}.txt").write_text("".join(f"{x.image_id}\n" for x in items), encoding="utf-8")
print(inventory.groupby(["dataset", "split"]).size())
''')],

"02_static_frame_selection.ipynb": [
md("# 02 — Gerçek kayıtlardan statik kare seçimi\nVideo ve görüntü dizilerinde görüntü hareketini ölçer; seçilen gerçek kareleri sürümlü ara çıktıya yazar."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import cv2, hashlib, numpy as np, pandas as pd
from physioload.data import assert_sample_coverage
from physioload.static_selection import select_static_frames
inventory = pd.read_csv(env.metadata_dir / env.processed_version / "dataset_inventory.csv")
out_dir = env.interim_dir / "static_frames" / env.processed_version
out_dir.mkdir(parents=True, exist_ok=True)
stride = int(os.environ.get("PHYSIOLOAD_FRAME_STRIDE", "10"))
max_trials = int(os.environ.get("PHYSIOLOAD_MAX_TRIALS", "0"))

def video_candidates(row):
    capture = cv2.VideoCapture(row.image_path)
    indices, gray = [], []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok: break
        if index % stride == 0:
            indices.append(index)
            gray.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120)))
        index += 1
    capture.release()
    if len(indices) < 5: return []
    activity = np.r_[np.nan, [np.mean(cv2.absdiff(gray[i-1], gray[i])) for i in range(1, len(gray))]]
    selected = select_static_frames(activity, frame_indices=np.asarray(indices), window=min(5, len(indices)), quantile=0.25)
    capture = cv2.VideoCapture(row.image_path)
    output=[]
    for selected_index in selected.frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(selected_index))
        ok, frame = capture.read()
        if ok: output.append((int(selected_index),frame,float(selected.threshold)))
    capture.release()
    return output

selected_rows = []
videos = inventory[inventory.source_kind == "video"]
if max_trials > 0: videos = videos.head(max_trials)
for row in videos.itertuples(index=False):
    for frame_index, frame, threshold in video_candidates(row):
        name = hashlib.sha256(f"{row.image_id}:{frame_index}".encode()).hexdigest()[:20] + ".jpg"
        target = out_dir / name
        cv2.imwrite(str(target), frame)
        payload = row._asdict(); payload.update({"static_frame_path": str(target), "selected_frame_index": frame_index,
                                                 "static_threshold": threshold, "selection_method": "grayscale_frame_difference"})
        selected_rows.append(payload)

# Görüntü dizileri de kendi deneme/kamera grupları içinde zamansal olarak seçilir.
image_groups = inventory[inventory.source_kind == "image"].groupby(["dataset","subject_id","trial_id","camera_id"], dropna=False)
for _, group in image_groups:
    group=group.sort_values("frame_index")
    thumbs=[]; valid_rows=[]
    for row in group.itertuples(index=False):
        image=cv2.imread(str(row.image_path),cv2.IMREAD_GRAYSCALE)
        if image is not None:
            thumbs.append(cv2.resize(image,(160,120))); valid_rows.append(row)
    if len(valid_rows)==1:
        chosen=[(valid_rows[0],np.nan,"provided_still_image")]
    elif len(valid_rows)>=5:
        activity=np.r_[np.nan,[np.mean(cv2.absdiff(thumbs[i-1],thumbs[i])) for i in range(1,len(thumbs))]]
        frame_numbers=np.asarray([int(row.frame_index) for row in valid_rows])
        selection=select_static_frames(activity,frame_indices=frame_numbers,window=min(5,len(valid_rows)),quantile=0.25)
        by_frame={int(row.frame_index):row for row in valid_rows}
        chosen=[(by_frame[int(index)],float(selection.threshold),"image_sequence_difference") for index in selection.frame_indices]
    else:
        continue
    for row,threshold,method in chosen:
        payload=row._asdict(); payload.update({"static_frame_path":row.image_path,"selected_frame_index":row.frame_index,
                                               "static_threshold":threshold,"selection_method":method})
        selected_rows.append(payload)
static_frames = pd.DataFrame(selected_rows)
if static_frames.empty: raise RuntimeError("Hiç statik kare üretilemedi.")
assert_sample_coverage(static_frames.to_dict("records"), minimum_subjects=5,
                       minimum_samples=30, minimum_pose_labels=0)
static_frames.to_csv(interim_version_dir / "static_frames.csv", index=False)
print(static_frames.groupby(["dataset", "split", "selection_method"]).size())
''')],

"03_pose_model_benchmark.ipynb": [
md("# 03 — Ortak şemada gerçek poz modeli karşılaştırması\nAynı gerçek kareleri MediaPipe ve RTMPose ile işler; yalnız ortak gözlenen landmarkları karşılaştırır."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import cv2, numpy as np, pandas as pd
from physioload.pose import MediaPipePoseEstimator, RTMPoseEstimator
from physioload.landmarks import COMMON_LANDMARKS, map_to_common
from physioload.reference import (load_mpi_inf_3dhp_reference, load_named_json_reference, camera_index_from_name,
                                  load_mpi_camera_calibration, load_camera_json, validated_reference_projection)

frames = pd.read_csv(interim_version_dir / "static_frames.csv")
limit = int(os.environ.get("PHYSIOLOAD_MAX_FRAMES", "0"))
if limit > 0: frames = frames.head(limit)
models = {"mediapipe": MediaPipePoseEstimator(), "rtmpose": RTMPoseEstimator()}
rows = []
def reference_frame_index(sample):
    if sample.source_kind == "video": return int(sample.selected_frame_index)
    key = "PHYSIOLOAD_MPI_IMAGE_FRAME_BASE" if sample.dataset == "MPI-INF-3DHP" else "PHYSIOLOAD_FIT3D_IMAGE_FRAME_BASE"
    base = int(os.environ.get(key, "1" if sample.dataset == "MPI-INF-3DHP" else "0"))
    return int(sample.selected_frame_index) - base
for sample in frames.itertuples(index=False):
    bgr = cv2.imread(str(sample.static_frame_path))
    if bgr is None: raise FileNotFoundError(sample.static_frame_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for backend, model in models.items():
        try:
            result = model.predict(rgb); common = map_to_common(result.keypoints_xy, result.confidence, backend=backend)
        except Exception as error:
            rows.append({"image_id": sample.image_id, "sample_frame": sample.selected_frame_index, "split": sample.split,
                         "dataset": sample.dataset, "subject_id": sample.subject_id, "trial_id": sample.trial_id,
                         "camera_id": sample.camera_id, "view_label": sample.view_label, "view_deviation_deg": sample.view_deviation_deg,
                         "backend": backend, "landmark": "__failure__", "error": repr(error)})
            continue
        for i, name in enumerate(COMMON_LANDMARKS):
            rows.append({"image_id": sample.image_id, "sample_frame": sample.selected_frame_index, "split": sample.split,
                         "dataset": sample.dataset, "subject_id": sample.subject_id, "trial_id": sample.trial_id,
                         "camera_id": sample.camera_id, "view_label": sample.view_label, "view_deviation_deg": sample.view_deviation_deg,
                         "backend": backend, "landmark": name,
                         "x": common.xy[i,0], "y": common.xy[i,1], "confidence": common.confidence[i],
                         "observed": bool(common.observed[i]), "inference_ms": result.inference_ms, "error": ""})
    reference = None
    if sample.dataset == "MPI-INF-3DHP" and isinstance(sample.reference_path, str) and sample.reference_path.endswith(".mat"):
        reference = load_mpi_inf_3dhp_reference(sample.reference_path, camera_index=camera_index_from_name(sample.camera_id),
                                                frame_index=reference_frame_index(sample))
    elif sample.dataset == "Fit3D" and isinstance(sample.reference_path, str) and sample.reference_path.endswith(".json"):
        reference = load_named_json_reference(sample.reference_path, frame_index=reference_frame_index(sample))
    if reference is not None:
        if not isinstance(sample.camera_path, str) or not sample.camera_path:
            raise RuntimeError(f"3B referans için kamera kalibrasyonu eksik: {sample.image_id}")
        camera = (load_mpi_camera_calibration(sample.camera_path, camera_index=camera_index_from_name(sample.camera_id))
                  if sample.dataset == "MPI-INF-3DHP" else load_camera_json(sample.camera_path, camera_id=sample.camera_id))
        reference_xy, reference_valid, projection_error, convention = validated_reference_projection(reference, camera)
        for i, name in enumerate(COMMON_LANDMARKS):
            rows.append({"image_id": sample.image_id, "sample_frame": sample.selected_frame_index, "split": sample.split,
                         "dataset": sample.dataset, "subject_id": sample.subject_id, "trial_id": sample.trial_id,
                         "camera_id": sample.camera_id, "view_label": sample.view_label, "view_deviation_deg": sample.view_deviation_deg,
                         "backend": "reference", "landmark": name,
                         "x": reference_xy[i,0], "y": reference_xy[i,1], "confidence": 1.0,
                         "observed": bool(reference_valid[i]), "inference_ms": 0.0, "error": "",
                         "projection_error_px": projection_error, "projection_convention": convention})
predictions = pd.DataFrame(rows)
from physioload.data import assert_sample_coverage
from physioload.static_selection import normalized_posture_descriptor, cluster_posture_descriptors

# Semantik etiketler yoksa dosya/deneme adından duruş tahmin edilmez. Her modelin
# ortak landmarkları önce pelvis merkezine ve gövde ölçeğine göre normalize
# edilir; aynı karenin model betimleri ortalanır ve gerçek geometri üç adsız
# gruba ayrılır. Bu gruplar klinik veya semantik duruş etiketi değildir.
unknown={"","unknown","unknown_pose","none","nan"}
pose_text=frames.pose_label.fillna("unknown").astype(str).str.lower()
if pose_text.isin(unknown).any():
    descriptor_rows=[]
    predicted=predictions[(predictions.backend != "reference") & (predictions.landmark != "__failure__")]
    for (image_id,sample_frame,backend),group in predicted.groupby(["image_id","sample_frame","backend"]):
        by_name=group.set_index("landmark")
        xy=np.full((len(COMMON_LANDMARKS),2),np.nan); observed=np.zeros(len(COMMON_LANDMARKS),dtype=bool)
        for index,name in enumerate(COMMON_LANDMARKS):
            if name in by_name.index:
                row=by_name.loc[name]
                if isinstance(row,pd.DataFrame): row=row.iloc[0]
                xy[index]=[row.x,row.y]; observed[index]=bool(row.observed)
        try:
            descriptor=normalized_posture_descriptor(xy,observed,COMMON_LANDMARKS)
        except ValueError:
            continue
        descriptor_rows.append({"image_id":image_id,"sample_frame":sample_frame,"backend":backend,"descriptor":descriptor})
    if not descriptor_rows:
        raise RuntimeError("Otomatik duruş gruplaması için geçerli landmark geometrisi yok.")
    descriptor_frame=pd.DataFrame(descriptor_rows)
    aggregated=[]
    for (image_id,sample_frame),group in descriptor_frame.groupby(["image_id","sample_frame"]):
        aggregated.append({"image_id":image_id,"sample_frame":sample_frame,
                           "descriptor":np.nanmean(np.vstack(group.descriptor),axis=0)})
    geometry=pd.DataFrame(aggregated)
    geometry["pose_group_index"]=cluster_posture_descriptors(np.vstack(geometry.descriptor),groups=3,seed=42)
    geometry["pose_label"]=geometry.pose_group_index.map(lambda value:f"geometry_group_{value}")
    group_map={(row.image_id,row.sample_frame):row.pose_label for row in geometry.itertuples()}
    frames["pose_label"]=[group_map.get((row.image_id,row.selected_frame_index),row.pose_label)
                          for row in frames.itertuples()]
    predictions["pose_label"]=[group_map.get((row.image_id,row.sample_frame),"") for row in predictions.itertuples()]
    geometry.drop(columns="descriptor").to_csv(metric_dir/"posture_geometry_groups.csv",index=False)
    frames.to_csv(interim_version_dir/"static_frames.csv",index=False)
else:
    label_map={(row.image_id,row.selected_frame_index):row.pose_label for row in frames.itertuples()}
    predictions["pose_label"]=[label_map.get((row.image_id,row.sample_frame),"") for row in predictions.itertuples()]
assert_sample_coverage(frames.to_dict("records"),minimum_subjects=5,minimum_samples=30,minimum_pose_labels=3)
predictions.to_csv(prediction_dir / "landmarks_common.csv", index=False)
failures = predictions[predictions.landmark == "__failure__"]
print("Tahmin satırı:", len(predictions), "başarısız örnek:", len(failures))
'''),
code(r'''from physioload.metrics import pck
metrics = []
valid = predictions[predictions.landmark != "__failure__"]
for (backend, split), group in valid[valid.backend != "reference"].groupby(["backend", "split"]):
    reference = valid[valid.backend == "reference"]
    merged = group.merge(reference, on=["image_id", "sample_frame", "landmark"], suffixes=("_pred", "_ref"))
    mask = merged.observed_pred & merged.observed_ref
    if mask.any():
        metrics.append({"backend": backend, "split": split, "landmarks": int(mask.sum()),
                        "pck_10px": pck(merged.loc[mask,["x_ref","y_ref"]], merged.loc[mask,["x_pred","y_pred"]], 10.0),
                        "mean_inference_ms": float(group.inference_ms.mean())})
benchmark = pd.DataFrame(metrics)
benchmark.to_csv(metric_dir / "pose_benchmark.csv", index=False)
print(benchmark)
''')],

"04_biomechanics.ipynb": [
md("# 04 — Gerçek tahminlerden biyomekanik ölçümler\nAçı, yönelim, asimetri ve yaklaşık 2B CoM üretir. Doğrulanmış yük/ölçek yoksa dış moment üretmez."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import numpy as np, pandas as pd, matplotlib.pyplot as plt
from physioload.geometry import joint_angle_degrees, segment_orientation_degrees, bilateral_asymmetry_degrees, SegmentMass, approximate_com_2d
from physioload.evaluation import temporal_median
pred = pd.read_csv(prediction_dir / "landmarks_common.csv")
pred = pred[pred.landmark != "__failure__"]

definitions = {
 "left_knee_angle": ("left_hip","left_knee","left_ankle"), "right_knee_angle": ("right_hip","right_knee","right_ankle"),
 "left_elbow_angle": ("left_shoulder","left_elbow","left_wrist"), "right_elbow_angle": ("right_shoulder","right_elbow","right_wrist")}
rows = []
keys = ["image_id","sample_frame","split","dataset","subject_id","trial_id","camera_id","backend"]
for key, group in pred.groupby(keys, dropna=False):
    points = {r.landmark: np.array([r.x,r.y], float) for r in group.itertuples() if bool(r.observed) and np.isfinite(r.x+r.y)}
    base = dict(zip(keys, key))
    angle_values = {}
    for name, (a,b,c) in definitions.items():
        computable = all(x in points for x in (a,b,c))
        value = joint_angle_degrees(points[a],points[b],points[c]) if computable else np.nan
        angle_values[name] = value
        rows.append({**base, "measurement": name, "value": value,
                     "unit": "degree", "projection_plane": "image_2d", "physically_computable": computable,
                     "reason": "" if computable else "missing_required_landmark"})
    if all(x in points for x in ("left_knee","left_ankle")):
        rows.append({**base,"measurement":"left_shank_orientation","value":segment_orientation_degrees(points["left_knee"],points["left_ankle"]),
                     "unit":"degree","projection_plane":"image_2d","physically_computable":True,"reason":""})
    if np.isfinite(angle_values["left_knee_angle"]) and np.isfinite(angle_values["right_knee_angle"]):
        rows.append({**base,"measurement":"knee_bilateral_asymmetry","value":bilateral_asymmetry_degrees(angle_values["left_knee_angle"],angle_values["right_knee_angle"]),
                     "unit":"degree","projection_plane":"image_2d","physically_computable":True,"reason":""})
    required_com = ("left_shoulder","right_shoulder","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle")
    if all(name in points for name in required_com):
        shoulder_mid=(points["left_shoulder"]+points["right_shoulder"])/2; hip_mid=(points["left_hip"]+points["right_hip"])/2
        segments=[SegmentMass(shoulder_mid,hip_mid,0.678,0.50),
                  SegmentMass(points["left_hip"],points["left_knee"],0.10,0.433),SegmentMass(points["right_hip"],points["right_knee"],0.10,0.433),
                  SegmentMass(points["left_knee"],points["left_ankle"],0.0465,0.433),SegmentMass(points["right_knee"],points["right_ankle"],0.0465,0.433)]
        com=approximate_com_2d(segments)
        for axis,value in zip(("x","y"),com):
            rows.append({**base,"measurement":f"com_projection_{axis}","value":value,"unit":"pixel","projection_plane":"image_2d",
                         "coefficient_source":"Winter (2009)","physically_computable":True,
                         "reason":"approximate_anthropometric_com_projection"})
    rows.append({**base,"measurement":"external_moment","value":np.nan,"unit":"N.m","projection_plane":"image_2d",
                 "physically_computable":False,"reason":"metric_scale_and_external_load_not_verified"})
measurements = pd.DataFrame(rows).sort_values(["backend","subject_id","trial_id","camera_id","measurement","sample_frame"])
measurements["value_a1"] = measurements.groupby(["backend","subject_id","trial_id","camera_id","measurement"], dropna=False)["value"].transform(
    lambda values: temporal_median(values.to_numpy(), window=5) if len(values) >= 2 else values.to_numpy())
measurements.to_csv(prediction_dir / "measurements.csv", index=False)
print(measurements.groupby(["backend","measurement"]).physically_computable.mean())
''')],

"05_uncertainty_propagation.ipynb": [
md("# 05 — Gerçek hata dağılımından ölçüm duyarlılığı\nBozunum büyüklüğünü yalnız train referans hatalarından çıkarır ve test etiketlerine bakmadan ölçüm bazlı Monte Carlo uygular."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import numpy as np, pandas as pd
from physioload.geometry import joint_angle_degrees
from physioload.sensitivity import measurement_sensitivity_profile
pred = pd.read_csv(prediction_dir / "landmarks_common.csv")
pred = pred[pred.landmark != "__failure__"]
reference = pred[pred.backend == "reference"]
estimated = pred[pred.backend != "reference"]
paired = estimated.merge(reference, on=["image_id","sample_frame","landmark","split"], suffixes=("_pred","_ref"))
paired = paired[(paired.split == "train") & paired.observed_pred & paired.observed_ref]
paired["position_error"] = np.hypot(paired.x_pred-paired.x_ref, paired.y_pred-paired.y_ref)
sigma = paired.groupby(["backend_pred","landmark"]).position_error.median().rename("sigma_px")
if sigma.empty: raise RuntimeError("Train referans eşleşmesi yok; gerçek bozunum büyüklüğü belirlenemedi.")

definitions = {"left_knee_angle": ("left_hip","left_knee","left_ankle"), "right_knee_angle": ("right_hip","right_knee","right_ankle"),
               "left_elbow_angle": ("left_shoulder","left_elbow","left_wrist"), "right_elbow_angle": ("right_shoulder","right_elbow","right_wrist")}
rows=[]
for key, group in estimated.groupby(["image_id","sample_frame","split","backend"]):
    image_id, frame, split, backend = key
    points={r.landmark:np.array([r.x,r.y]) for r in group.itertuples() if bool(r.observed) and np.isfinite(r.x+r.y)}
    for measurement,(a,b,c) in definitions.items():
        if not all(x in points and (backend,x) in sigma.index for x in (a,b,c)): continue
        local={a:points[a],b:points[b],c:points[c]}
        scale=float(np.median([sigma.loc[(backend,x)] for x in (a,b,c)]))
        profile=measurement_sensitivity_profile(local, lambda p,a=a,b=b,c=c:joint_angle_degrees(p[a],p[b],p[c]),
                                                sigma_px=scale,samples=1000,quantile=0.95,seed=42)
        for impact in profile:
            rows.append({"image_id":image_id,"sample_frame":frame,"split":split,"backend":backend,"measurement":measurement,
                         "landmark":impact.landmark,"sigma_px":scale,"mean_change_deg":impact.mean_absolute_change,
                         "q95_change_deg":impact.quantile_change,"valid_samples":impact.valid_samples})
sensitivity=pd.DataFrame(rows)
if sensitivity.empty: raise RuntimeError("Duyarlılık profili üretilemedi.")
sensitivity["normalized_impact"]=sensitivity.groupby(["image_id","sample_frame","backend","measurement"]).q95_change_deg.transform(
    lambda values: values/max(values.max(),np.finfo(float).eps))
sensitivity.to_csv(metric_dir / "measurement_sensitivity.csv",index=False)
impact=sensitivity.groupby(["backend","measurement","landmark"]).normalized_impact.mean().unstack(fill_value=0)
ax=impact.plot(kind="bar",figsize=(13,5),width=0.85)
ax.set_ylabel("Normalize hata etkisi"); ax.set_title("Gerçek bozunum sonuçlarından Hata Etki Haritası")
plt.tight_layout(); plt.savefig(figure_dir/"error_impact_map.png",dpi=160); plt.close()
print(sensitivity.groupby(["backend","measurement"]).q95_change_deg.describe())
''')],

"06_quality_gate_training.ipynb": [
md("# 06 — Train kalibrasyonu ve validation eşik seçimi\nModel bazlı kalibratörleri train'de öğrenir; A3/A4 eşiklerini yalnız validation'da dondurur."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import json, joblib, numpy as np, pandas as pd
from physioload.quality import fit_calibrator
from physioload.evaluation import select_acceptance_threshold, severe_error_metrics
measurements=pd.read_csv(prediction_dir/"measurements.csv")
pred=pd.read_csv(prediction_dir/"landmarks_common.csv")
sens=pd.read_csv(metric_dir/"measurement_sensitivity.csv")
angles=measurements[(measurements.backend!="reference") & measurements.measurement.str.endswith("_angle")].copy()
refs=measurements[measurements.backend=="reference"][["image_id","sample_frame","measurement","value"]].rename(columns={"value":"reference_value"})
features=angles.merge(refs,on=["image_id","sample_frame","measurement"],how="inner")
features["error_deg"]=(features.value-features.reference_value).abs()
severe_error_deg=float(os.environ.get("PHYSIOLOAD_SEVERE_ERROR_DEG","10.0"))
threshold_justification=os.environ.get("PHYSIOLOAD_THRESHOLD_JUSTIFICATION","").strip()
if not threshold_justification:
    threshold_justification=(
        f"{severe_error_deg:g} derece, test verisi görülmeden kaydedilen geçici "
        "mühendislik ağır-hata tanımıdır; klinik veya doğrulanmış standart "
        "değildir. A2/A3/A4 kabul eşikleri yalnız validation bölümünde seçilir."
    )
features["severe_error"]=(features.error_deg>severe_error_deg).astype(int)

confidence=pred[pred.backend!="reference"].groupby(["image_id","sample_frame","backend"]).confidence.agg(["mean","min"]).reset_index()
features=features.merge(confidence,on=["image_id","sample_frame","backend"],how="left")
sens_summary=sens.groupby(["image_id","sample_frame","backend","measurement"]).q95_change_deg.max().rename("sensitivity_deg").reset_index()
features=features.merge(sens_summary,on=["image_id","sample_frame","backend","measurement"],how="left")
features["sensitivity_penalty"]=(features.sensitivity_deg/30.0).clip(0,1)
def geometry_penalty(group):
    points={r.landmark:np.array([r.x,r.y]) for r in group.itertuples() if bool(r.observed) and np.isfinite(r.x+r.y)}
    pairs=[(("left_hip","left_knee"),("right_hip","right_knee")),(("left_knee","left_ankle"),("right_knee","right_ankle")),
           (("left_shoulder","left_elbow"),("right_shoulder","right_elbow"))]
    penalties=[]
    for left,right in pairs:
        if all(name in points for name in (*left,*right)):
            a=np.linalg.norm(points[left[0]]-points[left[1]]); b=np.linalg.norm(points[right[0]]-points[right[1]])
            penalties.append(abs(a-b)/max(a,b,np.finfo(float).eps))
    return float(np.mean(penalties)) if penalties else 1.0
geometry=pred[pred.backend!="reference"].groupby(["image_id","sample_frame","backend"]).apply(geometry_penalty).rename("geometry_penalty").reset_index()
features=features.merge(geometry,on=["image_id","sample_frame","backend"],how="left")
view=pred[pred.backend!="reference"].groupby(["image_id","sample_frame","backend"]).view_deviation_deg.first().reset_index()
features=features.merge(view,on=["image_id","sample_frame","backend"],how="left")
if features.view_deviation_deg.isna().any():
    raise RuntimeError("Kamera düzlemi sapması eksik; PHYSIOLOAD_CAMERA_VIEW_MAP ile doğrulanmış derece değerlerini sağlayın.")
cols_a3=["mean","min","view_deviation_deg","geometry_penalty"]
cols_a4=cols_a3+["sensitivity_penalty"]

models={}; thresholds={}; validation_metrics={}
for backend, group in features.groupby("backend"):
    train=group[group.split=="train"]; val=group[group.split=="validation"]
    if train.severe_error.nunique()<2 or val.empty: raise RuntimeError(f"{backend}: train iki sınıf ve validation örnekleri gerektirir")
    models[backend]={"A3":fit_calibrator(train[cols_a3],train.severe_error),"A4":fit_calibrator(train[cols_a4],train.severe_error)}
    thresholds[backend]={}
    geometry_choice=select_acceptance_threshold(val.error_deg,1-val.geometry_penalty,val.severe_error,minimum_coverage=0.50)
    thresholds[backend]["A2"]={**geometry_choice.__dict__,"geometry_penalty_max":1-geometry_choice.threshold}
    for stage,cols in [("A3",cols_a3),("A4",cols_a4)]:
        probability=models[backend][stage].predict_proba(val[cols])[:,1]; reliability=1-probability
        choice=select_acceptance_threshold(val.error_deg,reliability,val.severe_error,minimum_coverage=0.50)
        thresholds[backend][stage]=choice.__dict__
        validation_metrics[f"{backend}_{stage}"]=severe_error_metrics(val.severe_error,probability)
joblib.dump({"models":models,"features":{"A3":cols_a3,"A4":cols_a4}},calibrator_dir/"quality_gate.joblib")
(calibrator_dir/"thresholds.json").write_text(json.dumps({"selection_split":"validation","severe_error_deg":severe_error_deg,
                                                                "severe_error_status":"provisional_pre_registered",
                                                                "threshold_justification":threshold_justification,"thresholds":thresholds,
                                                                "validation_metrics":validation_metrics},indent=2)+"\n",encoding="utf-8")
features.to_csv(metric_dir/"quality_features.csv",index=False)
print(json.dumps(thresholds,indent=2))
''')],

"07_physical_validity_and_impact_map.ipynb": [
md("# 07 — Fiziksel geçerlilik ve bağımsız ölçüm kararları\nDondurulmuş kalibratörlerle her ölçümü bağımsız değerlendirir; dış momenti eksik fiziksel girdiler nedeniyle hesaplanamaz tutar."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import json, joblib, numpy as np, pandas as pd
from physioload.evaluation import make_ablation_statuses
bundle=joblib.load(calibrator_dir/"quality_gate.joblib")
thresholds=json.loads((calibrator_dir/"thresholds.json").read_text())["thresholds"]
features=pd.read_csv(metric_dir/"quality_features.csv")
test=features[features.split=="test"].copy()
rows=[]
for backend,group in test.groupby("backend"):
    score_a3=1-bundle["models"][backend]["A3"].predict_proba(group[bundle["features"]["A3"]])[:,1]
    score_a4=1-bundle["models"][backend]["A4"].predict_proba(group[bundle["features"]["A4"]])[:,1]
    states=make_ablation_statuses(geometry_penalty=group.geometry_penalty,score_a3=score_a3,score_a4=score_a4,
        physically_computable=group.physically_computable.astype(bool),geometry_threshold=thresholds[backend]["A2"]["geometry_penalty_max"],
        threshold_a3=thresholds[backend]["A3"]["threshold"],threshold_a4=thresholds[backend]["A4"]["threshold"])
    for index,(_,item) in enumerate(group.iterrows()):
        reason_a4="" if states["A4"][index]=="ACCEPTED" else ("missing_physical_inputs" if states["A4"][index]=="NOT_COMPUTABLE" else "validation_calibrated_reliability_below_threshold")
        for stage in ("A0","A1","A2","A3","A4"):
            rows.append({**item.to_dict(),"ablation":stage,"status":states[stage][index],
                         "reliability_score":1.0 if stage in {"A0","A1"} else (score_a3[index] if stage=="A3" else score_a4[index] if stage=="A4" else 1-item.geometry_penalty),
                         "reason":reason_a4 if stage=="A4" else ""})
decisions=pd.DataFrame(rows)
decisions.to_csv(prediction_dir/"measurement_decisions_test.csv",index=False)
print(decisions.groupby(["backend","ablation","status"]).size())
'''),
code(r'''# Dış moment ayrı bir ölçüm olarak fiziksel girdiler nedeniyle NOT_COMPUTABLE kalır.
moment_rows=[]
for backend in sorted(test.backend.unique()):
    moment_rows.append({"backend":backend,"measurement":"external_moment","status":"NOT_COMPUTABLE","value":None,"unit":"N.m",
                        "reason":"metric_scale_load_magnitude_application_point_and_direction_required"})
physical_summary=pd.DataFrame(moment_rows)
physical_summary.to_csv(prediction_dir/"physical_validity_summary.csv",index=False)
print(physical_summary)
''')],

"08_evaluation_reporting.ipynb": [
md("# 08 — Dondurulmuş test değerlendirmesi ve açıklanabilir rapor\nTest verisinde eşik seçmeden A0–A4 metriklerini hesaplar; köken bilgili HTML/JSON raporu üretir."), md(CONTRACT), code(BOOTSTRAP),
code(r'''import json, subprocess, numpy as np, pandas as pd
from physioload.evaluation import selective_summary
from physioload.reporting import write_html_report
decisions=pd.read_csv(prediction_dir/"measurement_decisions_test.csv")
summaries={}
for (backend,stage),group in decisions.groupby(["backend","ablation"]):
    errors=(group.value_a1-group.reference_value).abs().to_numpy() if stage=="A1" else group.error_deg.to_numpy()
    summaries[f"{backend}_{stage}"]=selective_summary(errors,group.reliability_score,group.status)
    expected=np.where(~group.physically_computable.astype(bool),"NOT_COMPUTABLE",np.where(group.severe_error.astype(bool),"REJECTED","ACCEPTED"))
    summaries[f"{backend}_{stage}"]["correct_status_rate"]=float(np.mean(group.status.to_numpy()==expected))
    if stage=="A4":
        reason_ok=((expected=="ACCEPTED") & group.reason.fillna("").eq("")) | ((expected=="NOT_COMPUTABLE") & group.reason.eq("missing_physical_inputs")) | ((expected=="REJECTED") & group.reason.eq("validation_calibrated_reliability_below_threshold"))
        summaries[f"{backend}_{stage}"]["correct_reason_rate"]=float(np.mean(reason_ok))
threshold_payload=json.loads((calibrator_dir/"thresholds.json").read_text())
git_commit=os.environ.get("PHYSIOLOAD_GIT_COMMIT","").strip()
if not git_commit:
    try: git_commit=subprocess.run(["git","-C",str(env.root),"rev-parse","HEAD"],capture_output=True,text=True,check=True).stdout.strip()
    except Exception as error: raise RuntimeError("Git commit kaydı gerekli; Git checkout kullanın veya PHYSIOLOAD_GIT_COMMIT ayarlayın.") from error
provenance={"data_version":env.processed_version,"model_version":"mediapipe-heavy_rtmpose-lightweight_v1",
            "thresholds":threshold_payload,"seed":42,"git_commit":git_commit,
            "datasets":["Fit3D","MPI-INF-3DHP"],"synthetic_only":False,"selection_split":"validation","evaluation_split":"test",
            "reason_distribution":{"|".join(map(str,key)):int(value) for key,value in decisions.groupby(["backend","ablation","reason"],dropna=False).size().items()}}
report=write_html_report(report_dir/"physioload_a0_a4_report.html",title="PhysioLoad AI — A0–A4 Gerçek Veri Değerlendirmesi",
    summaries=summaries,provenance=provenance,limitations=[
      "Tek RGB görüntüsünden gerçek GRF, CoP, kas kuvveti veya klinik risk üretilmez.",
      "N.m yalnız doğrulanmış ölçek ve eksiksiz dış yük tanımı varsa hesaplanabilir.",
      "Human3.6M erişim izni olmadığı için bu deney sürümünde kullanılmamıştır.",
      "MPI-INF-3DHP ve Fit3D lisans koşulları nedeniyle ham görüntüler rapora gömülmez."])
(metric_dir/"a0_a4_test_summary.json").write_text(
    json.dumps({"summaries":summaries,"provenance":provenance},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Rapor:",report)
print(pd.DataFrame(summaries).T)
''')],
}


def build_and_save() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in notebooks.items():
        payload = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"}, "physioload_pipeline": "real_data_v3"}, "nbformat": 4, "nbformat_minor": 5}
        (NB_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print("Notebook hazırlandı:", name)


if __name__ == "__main__":
    build_and_save()
