import json
from pathlib import Path

from physioload.experiment import make_run_id, split_hash, start_run
from physioload_env import setup_environment


def test_run_id_is_deterministic_and_parameter_sensitive():
    identity = {"seed": 42, "params": {"lr": 0.1}}
    assert make_run_id("quality gate", identity=identity) == make_run_id(
        "quality gate", identity=identity
    )
    assert make_run_id("quality gate", identity=identity) != make_run_id(
        "quality gate", identity={"seed": 43, "params": {"lr": 0.1}}
    )


def test_split_hash_tracks_content(tmp_path: Path):
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.txt").write_text("S01\n", encoding="utf-8")
    first = split_hash(splits)
    (splits / "train.txt").write_text("S02\n", encoding="utf-8")
    assert split_hash(splits) != first


def test_run_records_required_provenance_and_metrics(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHYSIOLOAD_GIT_COMMIT", "test-commit")
    monkeypatch.delenv("PHYSIOLOAD_PROCESSED_VERSION", raising=False)
    root = tmp_path / "repo"
    (root / "physioload").mkdir(parents=True)
    (root / "physioload_env.py").touch()
    env = setup_environment(root=root, user="berk-can")
    assert (env.raw_dir / "mpi_inf_3dhp").is_dir()
    (env.splits_dir / "train.txt").write_text("S01\n", encoding="utf-8")

    run = start_run(
        env,
        "quality-gate-calibration",
        params={"features": ["visibility"]},
        thresholds={"severe_error_deg": 10.0},
        model_version="logistic-regression-v1",
        seed=42,
    )
    run.record_metrics({"auroc": 0.9}, split="validation", synthetic_only=True)
    run.mark("completed")

    config = json.loads(run.config_path.read_text(encoding="utf-8"))
    metrics = json.loads(run.metrics_path.read_text(encoding="utf-8"))
    assert config["status"] == "completed"
    assert config["data_version"] == "v2_split844_research_audit"
    assert config["split_hash"] != "(none)"
    assert config["thresholds"] == {"severe_error_deg": 10.0}
    assert metrics["synthetic_only"] is True
    assert metrics["provenance"]["seed"] == 42
