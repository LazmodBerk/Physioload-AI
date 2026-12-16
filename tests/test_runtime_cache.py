from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from physioload.runtime_cache import (
    ResumableCsvBatches,
    _limit_selected_indices,
    representative_inventory_subset,
    run_static_frame_selection,
)


def test_resumable_csv_batches_round_trip(tmp_path: Path):
    store = ResumableCsvBatches(tmp_path / "checkpoint")
    store.append([{"value": 1}], ["job-1"])
    store.append([{"value": 2}], ["job-2"])

    resumed = ResumableCsvBatches(tmp_path / "checkpoint")
    assert resumed.completed_jobs == {"job-1", "job-2"}
    assert resumed.load().value.tolist() == [1, 2]


def test_image_selection_resumes_without_duplicate_rows(tmp_path: Path):
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    image_path = tmp_path / "still.jpg"
    assert cv2.imwrite(str(image_path), image)
    inventory = pd.DataFrame(
        [
            {
                "dataset": "Fit3D",
                "subject_id": "s1",
                "trial_id": "t1",
                "camera_id": "c1",
                "source_kind": "image",
                "frame_index": 0,
                "image_id": "sample-1",
                "image_path": str(image_path),
                "split": "train",
                "pose_label": "unknown",
            }
        ]
    )
    arguments = {
        "local_image_dir": tmp_path / "runtime" / "frames",
        "checkpoint_dir": tmp_path / "persistent",
        "checkpoint_every": 1,
    }
    first = run_static_frame_selection(inventory, **arguments)
    second = run_static_frame_selection(inventory, **arguments)
    assert len(first) == len(second) == 1
    assert second.iloc[0].selection_method == "provided_still_image"


def test_representative_subset_caps_each_dataset_split_and_spreads_subjects():
    rows = []
    for dataset in ("Fit3D", "MPI-INF-3DHP"):
        for split in ("train", "validation", "test"):
            for index in range(12):
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "subject_id": f"s{index % 4}",
                        "trial_id": f"t{index}",
                        "camera_id": "c1",
                        "source_kind": "video",
                        "image_id": f"{dataset}-{split}-{index}",
                    }
                )
    subset = representative_inventory_subset(
        pd.DataFrame(rows), max_jobs_per_dataset_split=6, seed=42
    )
    counts = subset.groupby(["dataset", "split"]).size()
    assert counts.eq(6).all()
    subjects = subset.groupby(["dataset", "split"]).subject_id.nunique()
    assert subjects.ge(4).all()


def test_static_frame_cap_keeps_low_activity_across_time():
    frame_indices = np.arange(10) * 10
    activity = np.array([9, 1, 8, 7, 2, 6, 5, 3, 4, 0], dtype=float)
    selected = frame_indices[[1, 4, 7, 9]]
    limited = _limit_selected_indices(selected, frame_indices, activity, maximum=2)
    np.testing.assert_array_equal(limited, [10, 90])
