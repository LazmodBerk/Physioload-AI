"""Regression for the corrected anatomical Fit3D J25 convention."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from physioload.reference_projection import FIT3D_JOINTS, MPI_JOINTS, REFERENCE_MAPPING_REVISION
from physioload import prevalidation


def test_fit3d_anatomical_leg_mapping():
    assert REFERENCE_MAPPING_REVISION == "fit3d_lr_r2"
    assert [FIT3D_JOINTS["left_" + j] for j in ("hip", "knee", "ankle")] == [1, 2, 3]
    assert [FIT3D_JOINTS["right_" + j] for j in ("hip", "knee", "ankle")] == [4, 5, 6]
    assert [FIT3D_JOINTS["left_" + j] for j in ("shoulder", "elbow", "wrist")] == [11, 12, 13]
    assert [FIT3D_JOINTS["right_" + j] for j in ("shoulder", "elbow", "wrist")] == [14, 15, 16]
    assert len(set(FIT3D_JOINTS.values())) == len(FIT3D_JOINTS)
    assert MPI_JOINTS["left_hip"] == 23 and MPI_JOINTS["right_hip"] == 18


def test_reference_projection_uses_corrected_indices(monkeypatch):
    xy = np.arange(50, dtype=float).reshape(1, 25, 2)
    monkeypatch.setattr(prevalidation, "project_fit3d", lambda *args: (xy.copy(), np.array([np.nan])))
    row = SimpleNamespace(dataset="Fit3D", image_id="fixture", sample_frame=0,
                          width=100, height=100, reference_path="unused", camera_path="unused")
    actual = {p["landmark"]: p for p in prevalidation.project_candidate(row)}
    assert actual["left_knee"]["x"] == 4
    assert actual["right_knee"]["x"] == 10
    assert actual["left_ankle"]["x"] == 6
    assert actual["right_ankle"]["x"] == 12


def test_static_notebook_imports_single_mapping():
    path = Path(__file__).resolve().parents[1] / "notebooks/02_static_frame_selection.ipynb"
    cells = json.loads(path.read_text())["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "from physioload.reference_projection import (" in source
    assert "FIT3D_JOINTS = {" not in source
    assert '"reference_mapping_revision": REFERENCE_MAPPING_REVISION' in source
