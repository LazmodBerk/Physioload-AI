import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import physioload_storage as storage

ROOT = Path(__file__).resolve().parents[1]


def test_reserved_completed_runs_are_never_claimed_for_writing(monkeypatch):
    for fn, identity, env_name, reserved in (
        (storage.physical_experiment_folder, storage.LOGICAL_EXPERIMENT_ID,
         "PHYSIOLOAD_NEW_EXPERIMENT_FOLDER", storage.PHYSICAL_EXPERIMENT_FOLDER),
        (storage.physical_benchmark_folder, storage.LOGICAL_BENCHMARK_ID,
         "PHYSIOLOAD_NEW_BENCHMARK_FOLDER", storage.PHYSICAL_BENCHMARK_FOLDER),
    ):
        monkeypatch.setenv(env_name, "fresh_run")
        with pytest.raises(RuntimeError, match="read-only"):
            fn(identity, resume_current=False)
        monkeypatch.setenv(env_name, reserved)
        with pytest.raises(ValueError, match="reserved"):
            fn("new_identity", resume_current=False)


def test_resume_missing_directory_does_not_create_it(tmp_path):
    env = storage.ResolvedEnvironment(SimpleNamespace(
        artifacts_root=tmp_path, data_root=tmp_path, user="berk-can",
        processed_version=storage.LOGICAL_DATA_VERSION, per_user_dirs=True,
    ))
    with pytest.raises(FileNotFoundError, match="directory missing"):
        env.experiment_dir(env.metrics_dir, storage.LOGICAL_EXPERIMENT_ID, resume_current=True)
    with pytest.raises(FileNotFoundError, match="directory missing"):
        env.benchmark_dir(storage.LOGICAL_BENCHMARK_ID, resume_current=True)
    assert not list(tmp_path.iterdir())


def test_new_design_cannot_reuse_final_data_namespace():
    for version in ("v1", "design_final", storage.LOGICAL_DATA_VERSION,
                    storage.LOGICAL_DATA_VERSION + "_design_final"):
        with pytest.raises(ValueError):
            storage.validate_new_design_version(version)
    assert storage.physical_data_version(storage.LOGICAL_DATA_VERSION + "_followup") == "followup"


def test_resume_cells_read_saved_files_without_modifying_them(tmp_path):
    import pandas as pd
    names = (
        "01_dataset_inventory", "04_biomechanics", "05_uncertainty_propagation",
        "06_quality_gate_training", "07_physical_validity_and_impact_map", "08_evaluation_reporting",
    )
    env = SimpleNamespace(metadata_dir=tmp_path / "metadata", splits_dir=tmp_path / "splits")
    scope = {"RESUME_CURRENT_DESIGN": True, "storage_layout": storage, "env": env,
             "display": lambda value: None}
    for key in ("prediction_dir", "metric_dir", "calibrator_dir", "interim_version_dir", "report_dir"):
        scope[key] = tmp_path / key
    cells = []
    for name in names:
        nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for source in code[1:2] if name == "01_dataset_inventory" else code[1:]:
            node = ast.parse(source).body[0]
            assert isinstance(node, ast.If) and ast.unparse(node.test) == "RESUME_CURRENT_DESIGN"
            paths = next(call.args[0] for call in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                         if isinstance(call, ast.Call) and ast.unparse(call.func) == "storage_layout.require_saved_files")
            for path in eval(compile(ast.Expression(paths), "<paths>", "eval"), scope):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("status,example\nACCEPTED,1\n" if path.suffix == ".csv" else "{}")
            cells.append(source)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for source in cells:
        exec(compile(source, "<resume-cell>", "exec"), scope)
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
    # Missing artifacts must stop the resume branch rather than falling through to recomputation.
    (scope["prediction_dir"] / "measurements.csv").unlink()
    with pytest.raises(FileNotFoundError, match="measurements.csv"):
        exec(compile(cells[1], "<resume-cell>", "exec"), scope)
