"""Validate/export the active final-design notebooks without regenerating legacy cells.

The notebooks under notebooks/ are the source of truth. Use --output-dir to
export clean copies; --source-ref restores from an explicit Git revision.
Never overwrite the canonical files with an obsolete notebook generator.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
VERSION = "v1_design_extended"
NOTEBOOKS = (
    "00_environment_check", "01_dataset_inventory", "02_static_frame_selection",
    "02c_extended_design_review", "03b_extended_design_benchmark",
    "04_biomechanics", "05_uncertainty_propagation",
    "06_quality_gate_training", "07_physical_validity_and_impact_map",
    "08_evaluation_reporting",
)

AUXILIARY_NOTEBOOKS = ()


def load_notebook(name: str, source_ref: str | None = None) -> dict:
    relative = f"notebooks/{name}.ipynb"
    if source_ref:
        source = subprocess.check_output(
            ["git", "show", f"{source_ref}:{relative}"], cwd=ROOT, text=True
        )
    else:
        source = (NB_DIR / f"{name}.ipynb").read_text(encoding="utf-8")
    return json.loads(source)


def validate_notebook(name: str, notebook: dict) -> dict:
    if notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
        raise ValueError(f"{name}: invalid notebook format")
    code_sources = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"{name}:cell_{index}", "exec")
            code_sources.append(source)
            cell["execution_count"] = None
            cell["outputs"] = []
    if not code_sources or f'"{VERSION}"' not in code_sources[0]:
        raise ValueError(f"{name}: expected {VERSION} bootstrap")
    return notebook


def build_and_save(output_dir: Path | None = None, source_ref: str | None = None) -> None:
    notebooks = {name: validate_notebook(name, load_notebook(name, source_ref))
                 for name in NOTEBOOKS}
    auxiliary = {name: validate_notebook(name, load_notebook(name, source_ref))
                 for name in AUXILIARY_NOTEBOOKS
                 if not source_ref or subprocess.run(["git", "cat-file", "-e", f"{source_ref}:notebooks/{name}.ipynb"], cwd=ROOT, capture_output=True).returncode == 0}
    if output_dir is not None:
        output_dir = output_dir.resolve()
        if output_dir == NB_DIR.resolve():
            raise ValueError("Export to a separate directory; canonical notebooks are not overwritten.")
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, notebook in {**notebooks, **auxiliary}.items():
            (output_dir / f"{name}.ipynb").write_text(
                json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
    print(f"{len(notebooks)} {VERSION} notebooks validated.")
    if auxiliary:
        print(f"{len(auxiliary)} manual reference-review helper notebook validated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-ref", help="Read notebooks from an explicit Git revision")
    args = parser.parse_args()
    build_and_save(args.output_dir, args.source_ref)
