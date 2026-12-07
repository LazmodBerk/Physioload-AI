"""Execute all PhysioLoad AI notebooks and persist executed copies."""

import sys
import asyncio
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physioload.terminal import tqdm
from physioload_env import setup_environment

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
ENV = setup_environment(root=ROOT)
OUTPUT_DIR = ENV.logs_dir / "executed_notebooks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIMEOUTS = {
    "00_environment_check.ipynb": 600,
    "01_dataset_inventory.ipynb": 21600,
    "02_static_frame_selection.ipynb": 21600,
    "03_pose_model_benchmark.ipynb": 21600,
    "04_biomechanics.ipynb": 3600,
    "05_uncertainty_propagation.ipynb": 21600,
    "06_quality_gate_training.ipynb": 3600,
    "07_physical_validity_and_impact_map.ipynb": 3600,
    "08_evaluation_reporting.ipynb": 3600,
}

success_count = 0
failed_count = 0

for name in tqdm(TIMEOUTS, desc="Notebook zinciri", unit="notebook"):
    nb_path = NB_DIR / name
    print(f"Calistiriliyor: {nb_path.name} ...")
    try:
        nb = nbformat.read(nb_path, as_version=4)
        ep = ExecutePreprocessor(timeout=TIMEOUTS.get(nb_path.name, 3600), kernel_name="python3")
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        output_path = OUTPUT_DIR / f"{nb_path.stem}.executed.ipynb"
        nbformat.write(nb, output_path)
        print(f"  -> BASARILI: {output_path}")
        success_count += 1
    except Exception as e:
        print(f"  -> HATA ({nb_path.name}): {e}")
        failed_count += 1
        # Downstream notebooks must not read stale outputs after an upstream failure.
        break

print(f"\nSonuc: {success_count} notebook basariyla calistirildi, {failed_count} hata.")

if failed_count:
    raise SystemExit(1)

