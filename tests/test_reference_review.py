import hashlib
import json

import pandas as pd
import pytest

from physioload.reference_review import ReviewSession


@pytest.fixture
def review(tmp_path):
    directory = tmp_path / "reference_review"
    (directory / "frame_evidence").mkdir(parents=True)
    image_id = "Fit3D::example.mp4"
    key = image_id + "::42"
    token = hashlib.sha256(key.encode()).hexdigest()[:24]
    path = directory / "frame_evidence" / (token + ".jpg")
    path.write_bytes(b"synthetic fixture only")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pd.DataFrame([dict(image_id=image_id, sample_frame=42, dataset="Fit3D",
                       subject_id="Fit3D::s01", trial_id="test_fixture", camera_id="cam",
                       review_path=str(path), status="review_required")]).to_csv(directory / "frame_evidence_queue.csv", index=False)
    template = {key: {"review_sha256": digest}}
    (directory / "camera_view_map.template.json").write_text(json.dumps({"views": template}))
    (directory / "pose_label_map.template.json").write_text(json.dumps({"pose_labels": template}))
    return directory, key, path


def choices(**override):
    return {**dict(reviewer="synthetic reviewer", alignment="yes", visibility="yes",
                   pose="standing", view="front", plane="yes", bilateral="yes",
                   notes="synthetic unit test only"), **override}


def test_resume_and_export_without_fabricating_degrees(review):
    directory, key, path = review
    session = ReviewSession(directory)
    assert session.summary()["reviewed"] == 0
    session.save(key, **choices())
    restored = ReviewSession(directory)
    assert restored.summary()["eligible_review"] == 1
    assert restored.summary()["with_view_deviation"] == 0
    camera, pose = restored.export()
    a = json.loads(camera.read_text())["views"][key]
    b = json.loads(pose.read_text())["pose_labels"][key]
    assert a["fit3d_overlay_verified"] and a["rgb_alignment_verified"] and b["verified"]
    assert a["deviation_deg"] is None
    assert a["review_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_rejection_never_becomes_approval(review):
    directory, key, _ = review
    session = ReviewSession(directory)
    session.save(key, **choices(alignment="no", visibility="unknown", plane="unknown", bilateral="no"))
    assert session.summary()["eligible_review"] == 0
    camera, pose = session.export()
    assert not json.loads(camera.read_text())["views"][key]["rgb_alignment_verified"]
    assert not json.loads(pose.read_text())["pose_labels"][key]["verified"]


def test_missing_notes_and_changed_hash_are_blocked(review):
    directory, key, path = review
    session = ReviewSession(directory)
    with pytest.raises(ValueError):
        session.save(key, **choices(notes=""))
    with pytest.raises(ValueError):
        session.save(key, **choices(deviation="20", deviation_basis=""))
    session.save(key, **choices())
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        session.export()


def test_unjustified_bilateral_is_blocked(review):
    directory, key, _ = review
    with pytest.raises(ValueError):
        ReviewSession(directory).save(key, **choices(plane="unknown"))


def test_geometry_review_ignores_old_queue_keys_without_deleting_records(review, monkeypatch):
    from physioload import independent_geometry_review as geometry

    directory, key, _ = review
    session = ReviewSession(directory)
    session.save(key, **choices())
    stale = "Fit3D::old.mp4::10"
    session.records[stale] = dict(session.records[key])
    good = dict(method=geometry.METHOD, reviewer="reviewer", notes="observed",
                bilateral="yes", evidence_sha256="source", rgb_sha256="rgb")
    path = directory / geometry.REVIEW_FILENAME
    path.write_text(json.dumps({"schema": 1, "records": {stale: good, key: good}}))
    before = path.read_bytes()
    called = []

    def evidence(current_session, current_key):
        called.append(current_key)
        # Match the original failure if an obsolete frame reaches evidence().
        current_session.evidence(current_key)
        return b"rgb", "source", "rgb"

    monkeypatch.setattr(geometry, "rgb_only_evidence", evidence)
    assert geometry.load_geometry_records(session) == {key: good}
    assert called == [key]
    assert path.read_bytes() == before

    # A current frame still must pass both hash checks.
    monkeypatch.setattr(geometry, "rgb_only_evidence", lambda *_: (b"rgb", "source", "different"))
    assert geometry.load_geometry_records(session) == {}
    assert path.read_bytes() == before


def test_reference_selection_angle_saved_separately(review):
    from physioload.design_extended import REVISION
    directory, key, _ = review
    session = ReviewSession(directory)
    suggestion = dict(auto_view="front_oblique", reference_torso_bearing_deg=26.26,
                      reference_view_basis=REVISION + ":camera_xyz;fixed_reference_up;horizontal_hips_shoulders;horizontal_camera_ray")
    record = session.save(key, **choices(view="front_oblique"), reference_suggestion=suggestion)
    assert record["deviation_deg"] is None
    assert record["deviation_basis"] == ""
    assert record["reference_selection"]["reference_torso_bearing_deg"] == 26.26
    assert session.summary()["with_view_deviation"] == 0
    camera, _ = session.export()
    exported = json.loads(camera.read_text())["views"][key]
    assert exported["deviation_deg"] is None
    assert exported["reference_selection"]["reference_torso_bearing_deg"] == 26.26
    session.save(key, **choices(view="front_oblique", alignment="no"), reference_suggestion=suggestion)
    assert not session.eligible(session.records[key])
