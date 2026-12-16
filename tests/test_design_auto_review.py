import numpy as np
from physioload.design_extended import REVISION
from physioload.design_auto_review import assess, NAMES, screen_maps

def suggestion(**kw):
    return dict(dict(auto_pose="standing",auto_view="front",reference_torso_bearing_deg=10.,
                     reference_view_basis=REVISION+":camera_xyz;fixed_reference_up;horizontal_hips_shoulders;horizontal_camera_ray"),**kw)

def points():
    coords={}
    for side,x in (("left",150),("right",250)):
        for n,dx,y in (("shoulder",0,100),("elbow",20,140),("wrist",30,180),("hip",0,220),("knee",0,300),("ankle",0,380)):
            coords[side+"_"+n]=[x+dx,y]
    return np.array([coords[n] for n in NAMES],float)

def test_pass_and_uncertainty():
    p=points()
    result=assess(p,p+2,500,500,suggestion(),.99)
    assert result["status"]=="screen_pass"
    assert result["bilateral"]=="yes"
    assert "view_deviation_deg" not in result
    assert assess(p,p+100,500,500,suggestion(),.99)["status"]=="review_required"
    assert assess(p,p,500,500,suggestion(),.99,.7)["status"]=="review_required"
    assert assess(p,p,500,500,suggestion(auto_view="front_oblique",reference_torso_bearing_deg=26.26),.99)["status"]=="review_required"
    q=p.copy();q[0]=np.nan
    assert assess(p,q,500,500,suggestion(),.99)["status"]=="review_required"
    assert assess(p,p,500,500,suggestion(auto_pose="unknown"),.99)["status"]=="review_required"

def test_maps_no_manual_or_bilateral_claim():
    r=assess(points(),points(),500,500,suggestion(),.99)
    r.update(review_path="evidence.jpg",review_sha256="hash")
    c,p=screen_maps({"yes":r,"no":dict(r,status="review_required")})
    assert set(c)==set(p)=={"yes"}
    assert c["yes"]["reviewer"]=="automatic_screen_not_human"
    assert not c["yes"]["bilateral_comparable"]
    assert "deviation_deg" not in c["yes"]


def test_audit_lock_preserves_disagreement_and_extends(tmp_path):
    import pandas as pd
    from types import SimpleNamespace
    from physioload.design_auto_review import audit_selection, AUDIT
    from physioload.reference_review import ReviewSession
    rows = pd.DataFrame([dict(image_id=f"f{i}", sample_frame=0, dataset="Fit3D",
        subject_id=f"s{i%5}", trial_id="t", camera_id="c", split="train",
        pose_label="standing", view_label="front", selection_review_source="automatic_screen")
        for i in range(32)])
    records = {f"f{i}::0":dict(status="screen_pass",fingerprint=f"fp{i}",review_sha256=f"h{i}",
                                  pose="standing",view="front") for i in range(32)}
    manual = {"f0::0":dict(alignment="no",visibility="yes",plane="yes",
                           pose="standing",view="front",review_sha256="h0")}
    session = SimpleNamespace(records=manual,eligible=ReviewSession.eligible)
    first = audit_selection(rows.iloc[:1],rows.iloc[:0],session,records,tmp_path)
    assert first["automatic_audit_reviewed"]==1 and not first["automatic_audit_met"]
    second = audit_selection(rows.iloc[1:],rows.iloc[:0],session,records,tmp_path)
    audit = pd.read_csv(tmp_path/AUDIT)
    assert second["automatic_audit_required"]==30
    assert "f0::0" in audit.key.values
    assert not bool(audit.loc[audit.key.eq("f0::0"),"agrees"].iloc[0])
    assert not second["automatic_audit_met"]
