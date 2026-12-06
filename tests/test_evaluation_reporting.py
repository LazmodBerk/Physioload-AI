import numpy as np
import pytest

from physioload.evaluation import make_ablation_statuses, select_acceptance_threshold
from physioload.reporting import write_html_report


def test_threshold_selection_respects_minimum_validation_coverage():
    result = select_acceptance_threshold(
        np.array([1.0, 2.0, 8.0, 12.0]), np.array([0.9, 0.8, 0.4, 0.1]),
        np.array([0, 0, 0, 1]), minimum_coverage=0.5,
    )
    assert result.coverage >= 0.5
    assert result.threshold >= 0.4


def test_a4_physical_invalidity_precedes_reliability():
    states = make_ablation_statuses(
        geometry_penalty=np.array([0.0, 0.0]), score_a3=np.array([1.0, 1.0]),
        score_a4=np.array([1.0, 0.0]), physically_computable=np.array([False, True]),
        geometry_threshold=0.3, threshold_a3=0.5, threshold_a4=0.5,
    )
    assert states["A4"].tolist() == ["NOT_COMPUTABLE", "REJECTED"]


def test_html_report_requires_and_records_provenance(tmp_path):
    path = write_html_report(tmp_path / "report.html", title="Test", summaries={"A0": {"mae": 1.0}},
        provenance={"data_version": "v2", "model_version": "m1", "thresholds": {}, "seed": 42, "git_commit": "abc"},
        limitations=["demo"])
    assert path.exists() and path.with_suffix(".json").exists()
    assert "data_version" in path.read_text()


def test_html_report_rejects_unknown_git_commit(tmp_path):
    with pytest.raises(ValueError, match="empty report provenance"):
        write_html_report(
            tmp_path / "report.html", title="Test", summaries={},
            provenance={"data_version": "v2", "model_version": "m1", "thresholds": {},
                        "seed": 42, "git_commit": "(unknown)"},
            limitations=[],
        )
