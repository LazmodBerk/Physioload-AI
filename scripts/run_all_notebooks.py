"""Execute all PhysioLoad AI notebooks and persist executed copies."""

import sys
import asyncio
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physioload_env import setup_environment

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
ENV = setup_environment(root=ROOT)
OUTPUT_DIR = ENV.logs_dir / "executed_notebooks" / ENV.processed_version
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ep = ExecutePreprocessor(timeout=600, kernel_name="python3")

success_count = 0
failed_count = 0

for nb_path in sorted(NB_DIR.glob("*.ipynb")):
    print(f"Calistiriliyor: {nb_path.name} ...")
    try:
        nb = nbformat.read(nb_path, as_version=4)
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
        output_path = OUTPUT_DIR / f"{nb_path.stem}.executed.ipynb"
        nbformat.write(nb, output_path)
        print(f"  -> BASARILI: {output_path}")
        success_count += 1
    except Exception as e:
        print(f"  -> HATA ({nb_path.name}): {e}")
        failed_count += 1

print(f"\nSonuc: {success_count} notebook basariyla calistirildi, {failed_count} hata.")

