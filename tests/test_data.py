import pytest

from physioload.data import (
    CANONICAL_DATASETS,
    SampleRecord,
    assert_no_group_leakage,
    assert_sample_coverage,
    canonical_dataset_name,
    group_split,
)


def record(subject: str, index: int) -> SampleRecord:
    return SampleRecord(str(index), "demo", subject, f"trial-{index}", "cam-1", f"{index}.png")


def test_group_split_has_no_subject_leakage():
    rows = [record(f"s{subject}", subject * 2 + frame) for subject in range(10) for frame in range(2)]
    split = group_split(rows)
    assert_no_group_leakage(split)
    assert sum(map(len, split.values())) == len(rows)


def test_eight_subjects_are_split_four_two_two():
    rows = [record(f"s{subject}", subject) for subject in range(8)]
    split = group_split(rows, seed=42)
    assert {name: len(items) for name, items in split.items()} == {
        "train": 4,
        "validation": 2,
        "test": 2,
    }


def test_leakage_check_rejects_overlap():
    row = record("same", 1)
    with pytest.raises(ValueError):
        assert_no_group_leakage({"train": [row], "validation": [row], "test": []})


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("Fit3D", "Fit3D"),
        ("human36m", "Human3.6M"),
        ("H36M", "Human3.6M"),
        ("MPI-INF-3DHP", "MPI-INF-3DHP"),
        ("mpi_inf_3dhp", "MPI-INF-3DHP"),
        ("3dhp", "MPI-INF-3DHP"),
    ],
)
def test_dataset_aliases_are_canonical(alias: str, expected: str):
    assert canonical_dataset_name(alias) == expected
    assert expected in CANONICAL_DATASETS


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="unsupported dataset"):
        canonical_dataset_name("unknown")


def test_project_plan_sample_coverage_is_enforced():
    rows = [
        {"subject_id": f"s{i % 5}", "pose_label": f"pose-{i % 3}"}
        for i in range(30)
    ]
    assert_sample_coverage(rows)
    with pytest.raises(ValueError, match="static-pose coverage"):
        assert_sample_coverage([{**row, "pose_label": "unknown"} for row in rows])

