"""Read the ten completed-design notebooks using a separate pinned worktree."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

from design_closeout import ACTIVE

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
PINNED_COMMIT = "50bf63dfc36d6571bc8c14e6288ac5f2582f70a3"


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    configured = os.environ.get("PHYSIOLOAD_ARTIFACTS_ROOT", "").strip()
    if not configured:
        raise RuntimeError("Set PHYSIOLOAD_ARTIFACTS_ROOT to the mounted PhysioLoad_AI_Project folder.")
    artifacts = Path(configured).expanduser().resolve()
    if not (artifacts / "storage_layout_manifest.json").is_file():
        raise FileNotFoundError(f"New storage layout manifest missing in {artifacts}")
    output_dir = ROOT / "outputs" / "logs" / "design_final" / "executed_notebooks"
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="physioload-pinned-") as tmp:
        worktree = Path(tmp) / "source"
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(worktree), PINNED_COMMIT], check=True)
        settings = {
            "PHYSIOLOAD_CODE_ROOT": str(worktree),
            "PHYSIOLOAD_STORAGE_ADAPTER": str(ROOT / "physioload_storage.py"),
            "PHYSIOLOAD_ARTIFACTS_ROOT": str(artifacts),
            "PHYSIOLOAD_GIT_COMMIT": PINNED_COMMIT[:7],
            "PHYSIOLOAD_PROCESSED_VERSION": "v1_design_extended",
        }
        previous = {key: os.environ.get(key) for key in settings}
        try:
            os.environ.update(settings)
            for name in ACTIVE:
                nb_path = NB_DIR / f"{name}.ipynb"
                print(f"Running {nb_path.name} ...", flush=True)
                nb = nbformat.read(nb_path, as_version=4)
                ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(
                    nb, {"metadata": {"path": str(NB_DIR)}}
                )
                output_path = output_dir / f"{name}.executed.ipynb"
                nbformat.write(nb, output_path)
                print(f"PASS {output_path}", flush=True)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(worktree)], check=True)
    print(f"PASS {len(ACTIVE)} design notebooks")


if __name__ == "__main__":
    main()
