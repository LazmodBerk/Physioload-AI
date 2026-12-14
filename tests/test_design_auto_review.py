import numpy as np
from physioload.design_extended import REVISION
from physioload.design_auto_review import assess, NAMES, screen_maps

def suggestion(**kw):
    return dict(dict(auto_pose="standing",auto_view="front",reference_torso_bearing_deg=10.,
                     reference_view_basis=REVISION+":camera_xyz;anatomical_shoulders_hips;torso_ray"),**kw)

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
