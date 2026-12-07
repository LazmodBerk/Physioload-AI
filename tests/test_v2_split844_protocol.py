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
    assert config["project"]["processed_version"] == DEFAULT_VERSION == "v2_split844_research_audit"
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
