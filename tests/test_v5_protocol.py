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
    assert config["project"]["processed_version"] == DEFAULT_VERSION == "v5_static_research"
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
