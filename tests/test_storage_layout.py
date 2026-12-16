import json
from pathlib import Path

import pytest

from physioload_env import setup_environment
from physioload_storage import (
    LOGICAL_BENCHMARK_ID,
    LOGICAL_DATA_VERSION,
    LOGICAL_EXPERIMENT_ID,
    PHYSICAL_BENCHMARK_FOLDER,
    PHYSICAL_DATA_VERSION,
    PHYSICAL_EXPERIMENT_FOLDER,
    physical_experiment_folder,
    resolve_recorded_path,
)


def test_logical_version_uses_clean_physical_paths(tmp_path):
    env = setup_environment(
        root=tmp_path,
        artifacts_root=tmp_path,
        data_root=tmp_path,
        user="berk-can",
        processed_version=LOGICAL_DATA_VERSION,
        per_user_dirs=True,
    )
    assert env.processed_version == LOGICAL_DATA_VERSION
    assert env.storage_version == PHYSICAL_DATA_VERSION
    assert env.processed_dir == tmp_path / "data" / "processed" / PHYSICAL_DATA_VERSION
    assert env.metrics_dir == (
        tmp_path / "users" / "berk-can" / "outputs" / "metrics" / PHYSICAL_DATA_VERSION
    )
    assert not (tmp_path / "data" / "processed" / LOGICAL_DATA_VERSION).exists()


def test_current_logical_ids_resolve_without_creating_legacy_folder(tmp_path):
    env = setup_environment(
        root=tmp_path,
        artifacts_root=tmp_path,
        data_root=tmp_path,
        user="berk-can",
        processed_version=LOGICAL_DATA_VERSION,
        per_user_dirs=True,
    )
    current = env.metrics_dir / PHYSICAL_EXPERIMENT_FOLDER
    current.mkdir()
    resolved = env.experiment_dir(
        env.metrics_dir, LOGICAL_EXPERIMENT_ID, resume_current=True
    )
    assert resolved == current
    assert not (env.metrics_dir / LOGICAL_EXPERIMENT_ID).exists()

    benchmark = (
        env.outputs_dir / "extended_benchmark" / PHYSICAL_DATA_VERSION
        / PHYSICAL_BENCHMARK_FOLDER
    )
    benchmark.mkdir(parents=True)
    assert env.benchmark_dir(LOGICAL_BENCHMARK_ID, resume_current=True) == benchmark


def test_new_experiment_requires_clean_alias_and_locks_identity(tmp_path, monkeypatch):
    env = setup_environment(
        root=tmp_path,
        artifacts_root=tmp_path,
        data_root=tmp_path,
        user="berk-can",
        processed_version="new_logic",
        per_user_dirs=True,
    )
    with pytest.raises(RuntimeError, match="PHYSIOLOAD_NEW_EXPERIMENT_FOLDER"):
        env.experiment_dir(env.metrics_dir, "engineering_prevalidation_deadbeef", resume_current=False)
    monkeypatch.setenv("PHYSIOLOAD_NEW_EXPERIMENT_FOLDER", "pilot_followup")
    claimed = env.experiment_dir(
        env.metrics_dir, "engineering_prevalidation_deadbeef", resume_current=False
    )
    identity = json.loads((claimed / "storage_identity.json").read_text())
    assert identity["logical_id"] == "engineering_prevalidation_deadbeef"
    assert physical_experiment_folder(
        "engineering_prevalidation_deadbeef", resume_current=False
    ) == "pilot_followup"
    monkeypatch.setenv("PHYSIOLOAD_NEW_EXPERIMENT_FOLDER", "pilot_2026")
    with pytest.raises(ValueError, match="year"):
        physical_experiment_folder(
            "engineering_prevalidation_other", resume_current=False
        )


def test_storage_layout_manifest_keeps_original_scientific_identity():
    path = Path(__file__).resolve().parents[1] / "configs" / "storage_layout_manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest["logical_data_version"] == LOGICAL_DATA_VERSION
    assert manifest["logical_experiment_id"] == LOGICAL_EXPERIMENT_ID
    assert manifest["logical_benchmark_id"] == LOGICAL_BENCHMARK_ID
    assert manifest["physical_experiment_folder"] == PHYSICAL_EXPERIMENT_FOLDER
    assert manifest["physical_benchmark_folder"] == PHYSICAL_BENCHMARK_FOLDER


def test_recorded_absolute_review_path_resolves_without_rewriting(tmp_path):
    env = setup_environment(
        root=tmp_path,
        artifacts_root=tmp_path,
        data_root=tmp_path,
        user="berk-can",
        processed_version=LOGICAL_DATA_VERSION,
        per_user_dirs=True,
    )
    recorded = (
        "/content/drive/MyDrive/PhysioLoad_AI_Project/users/berk-can/outputs/"
        "figures/v1_design_extended/reference_review/anatomical_lr_r3/frame.jpg"
    )
    assert resolve_recorded_path(recorded, env) == (
        tmp_path / "users" / "berk-can" / "outputs" / "figures" /
        "design_final" / "reference_review" / "anatomical_lr_r3" / "frame.jpg"
    )
