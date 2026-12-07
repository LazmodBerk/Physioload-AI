"""Regression checks for the canonical research notebook contract."""
import importlib.util
from pathlib import Path

import pytest
import yaml

from physioload_env import DEFAULT_VERSION

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebooks_and_default_version_agree():
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    assert config["project"]["processed_version"] == DEFAULT_VERSION == "v1"
    assert config["data"]["datasets"] == ["fit3d", "mpi_inf_3dhp"]
    script = load_script("build_rich_notebooks")
    script.build_and_save()
    assert len(script.NOTEBOOKS) == 9


def test_view_mapping_accepts_missing_and_structured_metadata():
    script = load_script("preflight_notebooks")
    script.validate_views({})
    script.validate_views({"Fit3D::cam": {"plane_valid": True, "deviation_deg": 5.0}})
    with pytest.raises(ValueError):
        script.validate_views({"Fit3D::cam": {"deviation_deg": 181}})
    with pytest.raises(ValueError):
        script.validate_views({"Fit3D::cam": {"plane_valid": "false"}})

def test_verified_metadata_requires_evidence():
    script = load_script("preflight_notebooks")
    script.validate_views({"Fit3D::cam": {"label": "front", "view_verified": True, "view_evidence": "review-log"}})
    with pytest.raises(ValueError):
        script.validate_views({"Fit3D::cam": {"rgb_alignment_verified": True}})
    script.validate_poses({})
    script.validate_poses({"image::0": {"label": "standing", "verified": True, "evidence": "review-log"}})
    with pytest.raises(ValueError):
        script.validate_poses({"image::0": {"label": "geometry_group_1", "verified": True, "evidence": "review-log"}})
    with pytest.raises(ValueError):
        script.validate_poses({"image::0": {"label": "standing", "verified": True}})


def test_v1_layout_separates_shared_data_from_user_results(tmp_path, monkeypatch):
    from physioload_env import setup_environment, validate_processed_version
    monkeypatch.delenv("PHYSIOLOAD_PROCESSED_VERSION", raising=False)
    drive = tmp_path / "drive"
    cache = tmp_path / "cache"
    env = setup_environment(root=tmp_path, data_root=drive, artifacts_root=drive,
                            raw_data_root=cache, user="berk-can")
    assert env.version_root == drive / "data"
    assert env.raw_dir == cache / "data" / "raw"
    shared = (env.metadata_dir, env.interim_dir, env.processed_dir, env.splits_dir)
    for directory in shared:
        assert directory.parent.parent == env.version_root
        assert directory.name == "v1"
        assert directory.is_dir()
    assert {path.name for path in env.version_root.iterdir()} == {
        "metadata", "interim", "processed", "splits"
    }
    for directory in (env.checkpoints_dir, env.calibrators_dir, env.predictions_dir,
                      env.metrics_dir, env.figures_dir, env.reports_dir, env.logs_dir,
                      env.reference_review_dir):
        assert directory.is_relative_to(env.user_root)
        assert directory.name == "v1"
        assert directory.is_dir()
        assert not directory.is_relative_to(env.version_root)
    assert env.with_version("v2_next").metadata_dir == drive / "data" / "metadata" / "v2_next"
    assert env.with_version("v2_next").metrics_dir == drive / "users" / "berk-can" / "outputs" / "metrics" / "v2_next"
    for name in ("raw", "archives", "metadata", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            validate_processed_version(name)


def test_every_notebook_has_progress_and_v1_bootstrap():
    import json
    script = load_script("build_rich_notebooks")
    for name in script.NOTEBOOKS:
        nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())
        code = "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code")
        assert "from physioload.terminal import tqdm" in code
        assert "from tqdm.auto" not in code
        if not name.startswith(("00_", "05_")):
            assert "from IPython.display import display" in code
            assert "display(" in code
            assert "print_table(" not in code
        assert "tqdm(" in code
        assert 'PHYSIOLOAD_PROCESSED_VERSION", "v1"' in code
        assert 'env.version_root' in code
