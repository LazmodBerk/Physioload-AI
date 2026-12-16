"""Run local closing checks without modifying experiment files."""
from pathlib import Path
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = (
    "00_environment_check", "01_dataset_inventory", "02_static_frame_selection",
    "02c_extended_design_review", "03b_extended_design_benchmark", "04_biomechanics",
    "05_uncertainty_propagation", "06_quality_gate_training",
    "07_physical_validity_and_impact_map", "08_evaluation_reporting",
)
def main():
    for name in ACTIVE:
        path = ROOT / "notebooks" / (name + ".ipynb")
        nb = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source, filename=f"{name}:cell{i}")
        print("PASS notebook syntax:", name, flush=True)
    commands = ([sys.executable, "-m", "pytest", "-q"],
                [sys.executable, "demo/app.py", "--self-test"])
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)
    print("PASS automated local closure checks. Manual camera/photo test and advisor sign-off are separate.")
if __name__ == "__main__":
    main()
