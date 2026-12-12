"""Design-only 2D measurement adapter; mirrors notebook 04–07 rules.

No new threshold fitting, no reference or physical load inference.
"""
from dataclasses import dataclass, field
import numpy as np
from physioload.geometry import (joint_angle_degrees, segment_orientation_degrees,
    bilateral_asymmetry_degrees, approximate_com_2d, SegmentMass)
from physioload.landmarks import map_to_common
from physioload.risk_profiles import available_risk_profile

ANGLES = {
    "left_knee_angle": ("Sol diz açısı", ("left_hip","left_knee","left_ankle")),
    "right_knee_angle": ("Sağ diz açısı", ("right_hip","right_knee","right_ankle")),
    "left_elbow_angle": ("Sol dirsek açısı", ("left_shoulder","left_elbow","left_wrist")),
    "right_elbow_angle": ("Sağ dirsek açısı", ("right_shoulder","right_elbow","right_wrist")),
}
TRUNK=("left_shoulder","right_shoulder","left_hip","right_hip")
SHANK=("left_knee","left_ankle")
KNEES=ANGLES["left_knee_angle"][1]+ANGLES["right_knee_angle"][1]
COM=TRUNK+("left_knee","right_knee","left_ankle","right_ankle")
LABELS={k:v[0] for k,v in ANGLES.items()}
LABELS.update(trunk_orientation="Gövde yönelimi",left_shank_orientation="Sol kaval yönelimi",
    knee_bilateral_asymmetry="Sağ–sol diz açı farkı",com_projection_x="Antropometrik X",
    com_projection_y="Antropometrik Y",external_force="Dış kuvvet",
    moment_arm="Moment kolu",external_moment="Dış moment")
UNITS={k:"°" for k in LABELS}
UNITS.update(com_projection_x=" px",com_projection_y=" px",external_force=" N",moment_arm=" m",external_moment=" N·m")
# These are the exact archive values, loaded from a versioned snapshot in the app.
PILOT_ID="engineering_prevalidation_30682ec36a02a51f"
@dataclass(frozen=True)
class Decision:
    name: str
    status: str
    reason: str
    reported_value: float|None=None
    risk: float|None=None
    threshold: float|None=None
    profile: str=""
    components: dict=field(default_factory=dict)
    origin: str=""

def segments(p,triple):
    a,b,c=triple
    return [(p[a],p[b]),(p[b],p[c])]
def trunk_segment(p):
    return [((p[TRUNK[2]]+p[TRUNK[3]])/2,(p[TRUNK[0]]+p[TRUNK[1]])/2)]
def angle(p,triple):
    return joint_angle_degrees(*(p[k] for k in triple))
def knees_segments(p):
    return segments(p,KNEES[:3])+segments(p,KNEES[3:])
def com(p):
    shoulders,hips=trunk_segment(p)[0][::-1]
    parts=[SegmentMass(shoulders,hips,.678,.50)]
    for side in ("left","right"):
        hip,knee,ankle=(p[side+"_"+k] for k in ("hip","knee","ankle"))
        parts.extend([SegmentMass(hip,knee,.10,.433),SegmentMass(knee,ankle,.0465,.433)])
    return approximate_com_2d(parts)
def definitions():
    defs={k:(t,lambda p,t=t:segments(p,t),lambda p,t=t:angle(p,t)) for k,(_,t) in ANGLES.items()}
    defs["trunk_orientation"]=(TRUNK,trunk_segment,lambda p:segment_orientation_degrees(*trunk_segment(p)[0]))
    defs["left_shank_orientation"]=(SHANK,lambda p:[(p[SHANK[0]],p[SHANK[1]])],
        lambda p:segment_orientation_degrees(p[SHANK[0]],p[SHANK[1]]))
    defs["knee_bilateral_asymmetry"]=(KNEES,knees_segments,lambda p:bilateral_asymmetry_degrees(angle(p,KNEES[:3]),angle(p,KNEES[3:])))
    for i,axis in enumerate(("x","y")):
        defs["com_projection_"+axis]=(COM,lambda p:trunk_segment(p)+knees_segments(p),lambda p,i=i:com(p)[i])
    return defs
DEFS=definitions()
def compute(name,points,diag):
    required,seg,calc=DEFS[name]
    if not all(k in points for k in required):
        raise ValueError("missing_required_landmark")
    lengths=[np.linalg.norm(a-b) for a,b in seg(points)]
    if not np.isfinite(lengths).all() or min(lengths)<.002*diag:
        raise ValueError("degenerate_segment")
    value=float(calc(points))
    if not np.isfinite(value): raise ValueError("invalid_measurement_geometry")
    g=min(1.,.002*diag/min(lengths))
    if len(lengths)==2: g=max(g,1-min(lengths)/max(lengths))
    return value,float(g)
def score(values):
    a=np.asarray(values,float)
    return float(1-np.clip(a.min(),0,1)) if np.isfinite(a).all() else np.nan
def evaluate(name,points,confidence,visibility,diag,thresholds,*,bilateral_verified=False):
    if name=="knee_bilateral_asymmetry" and not bilateral_verified:
        return Decision(name,"NOT_COMPUTABLE","bilateral_independent_review_missing")
    try: value,g=compute(name,points,diag)
    except (ValueError,KeyError,TypeError) as exc:
        reason=str(exc)
        return Decision(name,"NOT_COMPUTABLE",reason if reason in {"missing_required_landmark","degenerate_segment"} else "invalid_measurement_geometry")
    required=DEFS[name][0]
    middle=[]
    for level in (.001,.002,.004):
        for k in required:
            for axis in (0,1):
                for sign in (-1,1):
                    pp=points.copy()
                    pp[k]=points[k].copy()
                    pp[k][axis]+=sign*level*diag
                    try: changed,_=compute(name,pp,diag)
                    except (ValueError,KeyError,TypeError):
                        return Decision(name,"NOT_COMPUTABLE","unstable_perturbed_geometry")
                    diff=changed-value
                    if name.endswith("_orientation"): diff=(diff+180)%360-180
                    if level==.002: middle.append(abs(diff))
    c=score([confidence.get(k,np.nan) for k in required])
    v=score([visibility.get(k,np.nan) for k in required])
    u=min(1.,max(middle)/(diag*.04 if name.startswith("com_projection_") else 30.))
    risks={"C":c,"V":v,"B":np.nan,"G":g,"U":u}
    present={k for k,v in risks.items() if np.isfinite(v)}
    used=available_risk_profile("mediapipe",name,present)["A3"]
    profile="|".join(used)
    components={k:float(v) if np.isfinite(v) else None for k,v in risks.items()}
    if not set(used)<=present: return Decision(name,"REJECTED","model_risk_unavailable",components=components)
    cut=thresholds.get("mediapipe::"+name+"::"+profile)
    if not cut: return Decision(name,"REJECTED","invalid_frozen_threshold",profile=profile,components=components)
    risk=float(np.mean([risks[k] for k in used]))
    threshold=float(cut["risk_max"])
    # Equality at the archived boundary survives CSV/binary floating-point round trips.
    # This is numerical tolerance only, not a changed or fitted threshold.
    ok=risk<=threshold or bool(np.isclose(risk,threshold,rtol=0.,atol=1e-12))
    return Decision(name,"ACCEPTED" if ok else "REJECTED",
        "required_inputs_present_and_risk_within_threshold" if ok else "risk_above_frozen_threshold",
        value if ok else None,risk,threshold,profile,components,cut["origin"])
def analyze(pose,width,height,thresholds,*,bilateral_verified=False):
    common=map_to_common(pose.keypoints_xy,pose.confidence,backend="mediapipe")
    vis=map_to_common(pose.keypoints_xy,pose.visibility,backend="mediapipe").confidence if pose.visibility is not None else np.full(len(common.names),np.nan)
    observed=(common.observed & np.isfinite(common.xy).all(axis=1) &
        (common.xy[:,0]>=0)&(common.xy[:,0]<width)&(common.xy[:,1]>=0)&(common.xy[:,1]<height))
    points={k:common.xy[i].copy() for i,k in enumerate(common.names) if observed[i]}
    confidence=dict(zip(common.names,common.confidence));visibility=dict(zip(common.names,vis))
    d=[evaluate(k,points,confidence,visibility,np.hypot(width,height),thresholds,bilateral_verified=bilateral_verified) for k in DEFS]
    d.extend(Decision(k,"NOT_COMPUTABLE","verified_external_load_missing") for k in ("external_force","moment_arm","external_moment"))
    return d,common,observed
