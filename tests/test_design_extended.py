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
               reference_view_basis=REVISION + ":camera_xyz;anatomical_shoulders_hips;torso_ray")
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
