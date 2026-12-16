"""Exploratory optical-axis plane deviation. Not a production risk feature.

For a 3D joint triple, a plane normal parallel to the optical axis means
the local joint plane is parallel to the image plane. Near-collinear
triples do not define a stable plane and yield missing, not zero.
The same construction can be applied to predicted camera-oriented
world landmarks and independently aligned reference camera coordinates.
"""
import numpy as np

def plane_deviation_deg(triple, minimum_sine=.10):
    p=np.asarray(triple,dtype=float)
    if p.shape!=(3,3) or not np.isfinite(p).all(): return np.nan
    u,v=p[0]-p[1],p[2]-p[1]
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    if denom<=1e-12: return np.nan
    n=np.cross(u,v);norm=np.linalg.norm(n)
    if norm/denom<minimum_sine: return np.nan
    return float(np.degrees(np.arccos(np.clip(abs(n[2])/norm,0,1))))

def candidate_b(triple):
    alpha=plane_deviation_deg(triple)
    return float(min(1.,alpha/90.)) if np.isfinite(alpha) else np.nan

def self_test():
    p=np.array([[1.,0.,0.],[0.,0.,0.],[0.,1.,0.]])
    assert abs(plane_deviation_deg(p))<1e-9
    q=np.array([[0.,0.,1.],[0.,0.,0.],[0.,1.,0.]])
    assert np.isclose(plane_deviation_deg(q),90)
    theta=np.pi/4
    q=np.array([[np.cos(theta),0.,np.sin(theta)],[0.,0.,0.],[0.,1.,0.]])
    assert np.isclose(plane_deviation_deg(q),45)
    assert np.isclose(candidate_b(q),.5)
    assert np.isclose(candidate_b(q*3+42),.5)
    assert np.isnan(candidate_b([[1,0,0],[0,0,0],[-1,0,0]]))
    assert np.isnan(candidate_b(np.full((3,3),np.nan)))
    print("PASS: 7 candidate B geometry checks")

if __name__=="__main__": self_test()
