import numpy as np
import pandas as pd
import pytest

from physioload.auto_main_selection import (
    torso_orientation, balanced_pick, automatic_coverage_ok,
)


def torso(deg):
    # Camera x right, y down, z forward. At 0 degrees anatomical
    # right shoulder appears on image left (person faces camera).
    rad = np.deg2rad(deg)
    lateral = np.array([-np.cos(rad), 0., np.sin(rad)])
    center = np.array([0., 0., 5.])
    up = np.array([0., -1., 0.])
    return dict(left_shoulder=center+up-lateral/2,
                right_shoulder=center+up+lateral/2,
                left_hip=center-up-lateral/2,
                right_hip=center-up+lateral/2)


@pytest.mark.parametrize("degrees,label", [(0,"front"),(45,"oblique"),(90,"side"),(135,"oblique"),(180,"back"),(22.5,"unknown")])
def test_bearing(degrees, label):
    r = torso_orientation(torso(degrees))
    assert r["auto_view"] == label
    assert r["reference_torso_bearing_deg"] == pytest.approx(degrees, abs=1e-6)
    assert r["reference_frontal_plane_deviation_deg"] == pytest.approx(min(degrees,180-degrees), abs=1e-6)


def test_degenerate_reference():
    with pytest.raises(ValueError):
        torso_orientation({k: np.zeros(3) for k in torso(0)})


def pool(n=1400):
    records = []
    for i in range(n):
        subject = i % 12
        records.append(dict(image_id=f"f{i}", sample_frame=0,
            dataset="Fit3D" if subject % 2 else "MPI-INF-3DHP",
            subject_id=f"s{subject}", split="train" if subject<6 else "validation" if subject<9 else "test",
            pose_label=("standing","seated","arms_raised")[(i//12)%3],
            view_label=("front","back","side","oblique")[(i//12)%4],
            trial_id=f"t{i//48}", camera_id=f"c{(i//12)%4}"))
    return pd.DataFrame(records)


def test_balanced_exact_and_reproducible():
    rows = pool()
    a = balanced_pick(rows)
    b = balanced_pick(rows.sample(frac=1, random_state=21))
    assert len(a) == 1000
    assert a.image_id.tolist() == b.image_id.tolist()
    assert a.subject_id.nunique() == 12
    assert not a.duplicated(["image_id","sample_frame"]).any()
    assert automatic_coverage_ok(a)
    assert not automatic_coverage_ok(balanced_pick(rows[rows.view_label.ne("side")]))
    assert len(balanced_pick(rows.iloc[:50])) == 50


def test_duplicate_and_leakage_rejected():
    rows = pool(20)
    with pytest.raises(ValueError):
        balanced_pick(pd.concat([rows, rows.iloc[:1]], ignore_index=True))
    rows.loc[12,"split"] = "test"
    with pytest.raises(ValueError):
        balanced_pick(rows)
