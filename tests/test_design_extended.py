import numpy as np
import pandas as pd
import pytest
from physioload.design_extended import balanced_pick, coverage_table, classify_bearing, assert_four_model_grid, MODELS

def pool():
    return pd.DataFrame([dict(image_id=f"f{i}", sample_frame=0,
        subject_id=f"s{i%12}", split="validation" if i%12>=8 else "train",
        dataset="Fit3D" if i%12<6 else "MPI-INF-3DHP",trial_id=f"t{i//12}",camera_id=f"c{i%5}",
        pose_label=("standing","arms_raised","seated","squat")[(i//5)%4],
        view_label=("front","front_oblique","side","back_oblique","back")[i%5])
        for i in range(1200)])

def test_selection():
    p=pool()
    a=balanced_pick(p)
    b=balanced_pick(p.sample(frac=1,random_state=6))
    assert len(a)==150 and a.image_id.tolist()==b.image_id.tolist()
    assert not a.duplicated(["image_id","sample_frame"]).any()
    assert a.pose_label.nunique()==4 and a.view_label.nunique()==5
    assert a.subject_id.nunique()==12
    assert coverage_table(a,150).actual.sum()==300
    assert len(balanced_pick(p.iloc[:20]))==20
    with pytest.raises(ValueError):
        balanced_pick(pd.concat([p,p.iloc[:1]]))
    with pytest.raises(ValueError):
        balanced_pick(p.assign(split="test"))

@pytest.mark.parametrize("a,label",[(0,"front"),(22.5,"front_oblique"),(67.5,"side"),(112.5,"back_oblique"),(157.5,"back"),(180,"back")])
def test_boundaries(a,label):
    assert classify_bearing(a)==label

def test_grid():
    f=pool().iloc[:2]
    p=pd.DataFrame([dict(image_id=r.image_id,sample_frame=r.sample_frame,backend=m,landmark=n)
                    for r in f.itertuples() for m in MODELS for n in ("a","b")])
    assert_four_model_grid(p,f,("a","b"))
    with pytest.raises(ValueError):
        assert_four_model_grid(p.iloc[:-1],f,("a","b"))


def test_reference_orientation_metadata_is_not_independent_risk(tmp_path):
    from physioload.design_extended import REVISION, reference_selection_metadata, selection_reference_audit
    raw = dict(auto_view="front_oblique", reference_torso_bearing_deg=26.26,
               reference_view_basis=REVISION + ":camera_xyz;fixed_reference_up;horizontal_hips_shoulders;horizontal_camera_ray")
    metadata = reference_selection_metadata(raw)
    assert metadata["reference_torso_bearing_deg"] == 26.26
    assert metadata["reference_view_boundary_review"] is True
    assert metadata["reference_view_source"] == "calibrated_3d_reference_selection_only"
    assert "view_deviation_deg" not in metadata
    assert "deviation_deg" not in metadata
    assert reference_selection_metadata(dict(raw, reference_torso_bearing_deg=np.nan)) == {}
    assert reference_selection_metadata(dict(raw, auto_view="back")) == {}
    assert reference_selection_metadata(dict(raw, reference_view_basis=np.nan)) == {}
    sample = pool().iloc[:1].copy()
    pd.DataFrame([{**sample.iloc[0][["image_id", "sample_frame"]].to_dict(), **raw}]).to_csv(
        tmp_path / "design_reference_proposals.csv", index=False)
    audit = selection_reference_audit(sample, sample.iloc[:0], tmp_path)
    assert audit.iloc[0].reference_torso_bearing_deg == 26.26
    assert not bool(audit.iloc[0].reference_view_matches_manual)
    assert "view_deviation_deg" not in audit.columns
    assert "reference_torso_bearing_deg" not in sample.columns


def test_heading_invariant_to_bending_and_camera_rotation():
    from physioload.design_extended import torso_orientation
    up=np.array([0.,-1.,0.])
    for yaw in (0.,45.,90.,135.,180.):
        rad=np.radians(yaw)
        lateral=np.array([-np.cos(rad),0.,np.sin(rad)])
        forward=np.cross(up,lateral)
        pelvis=np.array([0.,0.,5.])
        for pitch in (0.,35.,70.,90.,110.):
            r=np.radians(pitch)
            torso=np.cos(r)*up+np.sin(r)*forward
            shoulders=pelvis+torso
            points={"left_hip":pelvis-.2*lateral,"right_hip":pelvis+.2*lateral,
                    "left_shoulder":shoulders-.25*lateral,"right_shoulder":shoulders+.25*lateral}
            for roll in (0.,30.):
                v=np.radians(roll)
                rot=np.array([[np.cos(v),-np.sin(v),0],[np.sin(v),np.cos(v),0],[0,0,1.]])
                actual=torso_orientation({k:rot@x for k,x in points.items()},rot@up)
                assert actual["reference_torso_bearing_deg"]==pytest.approx(yaw,abs=1e-6)
                assert actual["reference_torso_tilt_deg"]==pytest.approx(pitch,abs=1e-6)


def test_world_up_consensus_rejects_unreliable_calibration():
    from physioload.design_extended import consensus_up
    vectors=[[0,0,1.]]*10+[[1.,0,0]]*2
    up,info=consensus_up(vectors,["a","b"]*6)
    assert np.allclose(up,[0,0,1]) and info["support"]==10
    with pytest.raises(ValueError):
        consensus_up([[0,0,1.]]*6,["a","b"]*3)
    with pytest.raises(ValueError):
        consensus_up([[0,0,1.]]*6+[[1.,0,0]]*6,["a","b"]*6)


def test_one_time_reset_preserves_frames_and_v1(tmp_path):
    from types import SimpleNamespace
    from physioload.design_orientation_reset import reset_orientation_once
    r,m,p=(tmp_path/x for x in ("review","metrics","processed"))
    for folder in (r,m,p):
        folder.mkdir()
    for folder,name in ((r,"manual_review_journal.json"),(r,"frame_evidence_queue.csv"),
                        (m,"automatic_review_audit.csv"),(p,"prevalidation_selection.csv")):
        (folder/name).write_text("original")
    env=SimpleNamespace(processed_version="v1_design_extended",reference_review_dir=r,metrics_dir=m,processed_dir=p)
    archive=reset_orientation_once(env)
    assert (archive/"review"/"manual_review_journal.json").read_text()=="original"
    assert (archive/"processed"/"prevalidation_selection.csv").is_file()
    assert (r/"frame_evidence_queue.csv").is_file()
    (r/"manual_review_journal.json").write_text("new")
    reset_orientation_once(env)
    assert (r/"manual_review_journal.json").read_text()=="new"
    with pytest.raises(ValueError):
        reset_orientation_once(SimpleNamespace(processed_version="v1"))


@pytest.mark.parametrize("kind,trial,expected", [
    ("hinge", "", "trunk_flexion"),
    ("extended_seat", "", "unknown"),
    ("extended_seat", "sitting", "seated"),
    ("bent_seat", "sitting", "seated"),
    ("bent_seat", "squat", "squat"),
    ("bent_seat", "", "unknown"),
])
def test_pose_support_ambiguity(kind, trial, expected):
    from physioload.design_extended import pose_proposal
    # Synthetic world with positive z vertical. Support itself is not observed.
    hip = np.array([0.,0.,1.])
    shoulder = hip + np.array([0.,.8,.4])
    if kind == "hinge":
        knee, ankle = hip + [0,0,-.5], hip + [0,0,-1.]
    elif kind == "extended_seat":
        knee, ankle = hip + [0,.5,0], hip + [0,1.,0]
    else:
        knee, ankle = hip + [0,.5,0], hip + [0,.5,-.5]
    points = {}
    for side, x in (("left",-.15),("right",.15)):
        for name, v in (("hip",hip),("shoulder",shoulder),("knee",knee),
                        ("ankle",ankle),("wrist",shoulder + [0,0,-.5])):
            points[side+"_"+name] = v + [x,0,0]
    assert pose_proposal(points,trial,np.array([0.,0.,1.])) == expected
