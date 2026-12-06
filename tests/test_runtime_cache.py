from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from physioload.runtime_cache import ResumableCsvBatches, run_static_frame_selection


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
