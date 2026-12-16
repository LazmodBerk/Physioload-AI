"""Independent RGB screening for the extended design pilot, not ground truth.

Reference-assisted screening is used only for sample selection. Keypoint R-CNN
is not one of the four benchmark backends. Screening output is never a risk
feature, and RGB pose agreement is only a visibility proxy.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd

from physioload.landmarks import COCO17_INDEX
from physioload.reference_review import atomic_json, read_json, POSES
from physioload.design_extended import reference_selection_metadata, review_suggestions, balanced_pick

METHOD = "independent_keypointrcnn_rgb_screen_v2_ground_heading"
CACHE = "automatic_review_screen.json"
AUDIT = "automatic_review_audit.csv"
KEY = ["image_id", "sample_frame"]
NAMES = tuple(n for n in COCO17_INDEX if n != "nose")
TRIPLES = tuple(tuple(side + "_" + n for n in names)
                for side in ("left", "right")
                for names in (("hip", "knee", "ankle"), ("shoulder", "elbow", "wrist")))
LIMITS = {"person_score": .85, "second_person_score": .50, "min_body_diagonal_px": 100.,
          "median_distance_body_diagonal": .06, "max_distance_body_diagonal": .15,
          "min_segment_image_diagonal": .002, "border_px": 2.}
AUDIT_SIZE = 30
AUDIT_MIN_AGREEMENT = .90


def _inside(points, width, height):
    p = np.asarray(points, dtype=float)
    m = LIMITS["border_px"]
    return bool(p.shape == (len(NAMES), 2) and np.isfinite(p).all()
                and (p[:, 0] >= m).all() and (p[:, 0] < width-m).all()
                and (p[:, 1] >= m).all() and (p[:, 1] < height-m).all())


def _segments(points, diagonal):
    data = dict(zip(NAMES, points))
    return all(np.linalg.norm(data[a]-data[b]) >= LIMITS["min_segment_image_diagonal"]*diagonal
               and np.linalg.norm(data[c]-data[b]) >= LIMITS["min_segment_image_diagonal"]*diagonal
               for a,b,c in TRIPLES)


def bilateral_proposal(points):
    """RGB-only 2D separation/length heuristic, not independent human evidence."""
    p = dict(zip(NAMES, np.asarray(points, float)))
    torso = np.linalg.norm((p["left_shoulder"]+p["right_shoulder"]
                           -p["left_hip"]-p["right_hip"])/2)
    if not np.isfinite(torso) or torso <= 0:
        return "unknown"
    widths = [np.linalg.norm(p["left_"+n]-p["right_"+n])/torso
              for n in ("hip","knee","ankle")]
    lengths = [[np.linalg.norm(p[s+"_"+a]-p[s+"_"+b])
                for a,b in (("hip","knee"),("knee","ankle"))] for s in ("left","right")]
    if min(widths) < .20 or min(min(x) for x in lengths) <= 0:
        return "unknown"
    ratios = [min(a,b)/max(a,b) for a,b in zip(*lengths)]
    return "yes" if min(ratios) >= .70 else "unknown"


def assess(reference, prediction, width, height, suggestion, score, second_score=0.):
    """Pure screening rules. No pose output is a visibility guarantee."""
    reference, prediction = np.asarray(reference, float), np.asarray(prediction, float)
    meta = reference_selection_metadata(suggestion)
    pose = suggestion.get("auto_pose", "unknown")
    view = meta.get("reference_view_label", "unknown")
    reasons = []
    if not meta or meta["reference_view_boundary_review"]:
        reasons.append("kamera yönü belirsiz veya sınıra yakın")
    if pose not in POSES or pose in {"unknown","other"}:
        reasons.append("duruş belirsiz")
        pose = "unknown"
    person_ok = (math.isfinite(score) and math.isfinite(second_score)
                 and score >= LIMITS["person_score"] and second_score < LIMITS["second_person_score"])
    if not person_ok:
        reasons.append("tek kişi RGB kanıtı yetersiz")
    ref_inside = _inside(reference,width,height)
    rgb_inside = _inside(prediction,width,height)
    if not ref_inside:
        reasons.append("referans noktası eksik veya kenara yakın")
    if not rgb_inside:
        reasons.append("RGB eklem önerisi eksik veya kenara yakın")
    alignment, plane, visibility = "unknown", "unknown", "unknown"
    bilateral = "unknown"
    median = maximum = None
    if ref_inside and rgb_inside:
        size = float(np.linalg.norm(np.ptp(reference,axis=0)))
        if size < LIMITS["min_body_diagonal_px"]:
            reasons.append("kişi görüntüde küçük")
        else:
            errors = np.linalg.norm(reference-prediction,axis=1)/size
            median, maximum = float(np.median(errors)), float(np.max(errors))
            if median <= LIMITS["median_distance_body_diagonal"] and maximum <= LIMITS["max_distance_body_diagonal"]:
                alignment = "yes"
                visibility = "yes" if person_ok else "unknown"
            else:
                reasons.append("RGB ve referans noktaları yeterince uyuşmuyor")
        diagonal = math.hypot(width,height)
        if _segments(reference,diagonal) and _segments(prediction,diagonal):
            plane = "yes"
            bilateral = bilateral_proposal(prediction) if person_ok else "unknown"
        else:
            reasons.append("2B açı segmenti kısa veya geçersiz")
    if alignment != "yes" or visibility != "yes" or plane != "yes":
        reasons.append("otomatik uygunluk kanıtı tamamlanmadı")
    notes = ("Otomatik RGB+referans ön elemesi; insan onayı değildir. "
             + (f"12 nokta; normalize medyan fark={median:.4f}, en büyük fark={maximum:.4f}. " if median is not None else "")
             + f"Kişi skoru={score:.3f}; 2B segment={plane}; görünürlük yalnız RGB uyum vekilidir. "
             + ("; ".join(reasons) if reasons else "Sabit ön eleme kuralları sağlandı."))
    return dict(status="review_required" if reasons else "screen_pass", alignment=alignment,
                visibility=visibility, plane=plane, bilateral=bilateral, pose=pose, view=view, notes=notes,
                median_normalized_distance=median, max_normalized_distance=maximum,
                person_score=float(score) if math.isfinite(score) else None, reference_selection=meta)


class RGBChecker:
    def __init__(self):
        import torch
        from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
        self.model = keypointrcnn_resnet50_fpn(weights=self.weights).eval().to(self.device)
        self.transform = self.weights.transforms()

    def __call__(self, bgr):
        tensor = self.torch.from_numpy(np.ascontiguousarray(bgr[:,:,::-1])).permute(2,0,1)
        with self.torch.inference_mode():
            out = self.model([self.transform(tensor).to(self.device)])[0]
        scores = out["scores"].detach().cpu().numpy()
        order = np.argsort(-scores)
        if not len(order):
            return np.full((len(NAMES),2),np.nan), 0., 0.
        i = int(order[0])
        pts = out["keypoints"][i].detach().cpu().numpy()
        return np.asarray([pts[COCO17_INDEX[n],:2] for n in NAMES],float), float(scores[i]), float(scores[order[1]]) if len(order)>1 else 0.


def screen_queue(session, frames, maximum_error, checker_factory=RGBChecker):
    """Resume using frame identity, evidence hash, projection and protocol."""
    from physioload.prevalidation import project_candidate
    from physioload.terminal import tqdm
    path = session.directory / CACHE
    old = read_json(path, {"schema":1,"records":{}})
    if old.get("schema") != 1:
        raise ValueError("Unknown automatic screening schema")
    records = old["records"]
    protocol = {"method":METHOD, "limits":LIMITS, "weights":"KeypointRCNN_ResNet50_FPN_Weights.COCO_V1",
                "torch":version("torch"),"torchvision":version("torchvision"),"projection_limit":float(maximum_error)}
    protocol_id = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    suggestions = review_suggestions(session).set_index("key").to_dict("index")
    lookup = {f"{r.image_id}::{int(r.sample_frame)}":r for r in frames.itertuples(index=False)}
    checker = None
    active = {}
    dirty = 0
    try:
        for key in tqdm(session.rows.key,desc="02c | Bağımsız RGB ön eleme",unit="kare"):
            row = lookup.get(key)
            suggestion = suggestions.get(key,{})
            try:
                _, evidence_path, content, digest = session.evidence(key)
                if row is None:
                    raise ValueError("static frame missing")
                projected = project_candidate(row,maximum_error)
                coords = {v["landmark"]:(v["x"],v["y"]) for v in projected if v["observed"]}
                reference = np.asarray([coords.get(n,(np.nan,np.nan)) for n in NAMES],float)
                meta = reference_selection_metadata(suggestion)
                fingerprint = hashlib.sha256((protocol_id+digest+json.dumps(meta,sort_keys=True)
                    +str(suggestion.get("auto_pose","unknown"))+str(row.width)+":"+str(row.height)).encode()
                    +reference.tobytes()).hexdigest()
                cached = records.get(key,{})
                if cached.get("fingerprint")==fingerprint:
                    active[key] = cached
                    continue
                pair = cv2.imdecode(np.frombuffer(content,dtype=np.uint8),cv2.IMREAD_COLOR)
                if pair is None or pair.shape[:2] != (int(row.height),2*int(row.width)):
                    raise ValueError("RGB/overlay layout mismatch")
            except (ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as exc:
                active[key] = dict(status="review_required",alignment="unknown",visibility="unknown",
                    plane="unknown",bilateral="unknown",pose="unknown",view="unknown",
                    notes="Ön eleme girdisi eksik: "+str(exc))
                records[key] = active[key]
                dirty += 1
                if dirty >= 10:
                    atomic_json(path,{"schema":1,"records":records})
                    dirty=0
                continue
            if not meta or meta["reference_view_boundary_review"] or suggestion.get("auto_pose") not in POSES or suggestion.get("auto_pose") in {"unknown","other"}:
                outcome = assess(reference,np.full_like(reference,np.nan),int(row.width),int(row.height),suggestion,0.)
            else:
                if checker is None:
                    checker = checker_factory()
                prediction, score, second = checker(pair[:,:int(row.width)])
                outcome = assess(reference,prediction,int(row.width),int(row.height),suggestion,score,second)
            record = dict(outcome,fingerprint=fingerprint,review_sha256=digest,review_path=str(evidence_path),
                          protocol=protocol,device=getattr(checker,"device","not_run"))
            records[key] = record
            active[key] = record
            dirty += 1
            if dirty >= 10:
                atomic_json(path,{"schema":1,"records":records})
                dirty=0
    finally:
        if dirty:
            atomic_json(path,{"schema":1,"records":records})
    return active


def screen_maps(records):
    """Machine records, separate from the human journal; only provisional passes."""
    cameras, poses = {}, {}
    for key, r in records.items():
        if r.get("status")!="screen_pass":
            continue
        common = dict(review_path=r["review_path"], review_sha256=r["review_sha256"],
                      reviewer="automatic_screen_not_human", method=METHOD)
        note = r["notes"]
        cameras[key] = dict(common,label=r["view"],view_verified=True,view_evidence=note,
            rgb_alignment_verified=True,alignment_evidence=note,
            fit3d_overlay_verified=True,fit3d_overlay_evidence=note,
            plane_valid=True,bilateral_comparable=False)
        poses[key] = dict(common,label=r["pose"],verified=True,evidence=note)
    return cameras,poses


def audit_selection(selected, reserve, session, records, metrics_dir):
    """Lock the initial selected machine-pass audit; retain rejected disagreements."""
    combined = pd.concat([selected.assign(scope="main"),reserve.assign(scope="reserve")],ignore_index=True)
    combined["key"] = combined.image_id.astype(str)+"::"+combined.sample_frame.astype(int).astype(str)
    subset = combined[combined.key.map(lambda k: records.get(k,{}).get("status")=="screen_pass")]
    lockpath = Path(metrics_dir)/"automatic_review_audit_lock.json"
    lock = read_json(lockpath, {"records":[]})
    valid_lock = bool(lock["records"]) and all(
        records.get(a["key"],{}).get("fingerprint")==a["fingerprint"] for a in lock["records"])
    if not valid_lock:
        # Preserve the original audit, including disagreements, before a changed
        # proposal fingerprint requires a new locked sample. Human journal stays.
        if lock["records"]:
            import shutil
            archive = Path(metrics_dir) / "audit_history"
            archive.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()[:16]
            for source in (lockpath, Path(metrics_dir)/AUDIT):
                destination = archive / (digest + "_" + source.name)
                if source.is_file() and not destination.exists():
                    shutil.copy2(source, destination)
        lock = {"records":[]}
    # If the first selection was incomplete, extend rather than replace the
    # original audit when more machine-passed candidates become available.
    locked_keys = {a["key"] for a in lock["records"]}
    remaining = subset[~subset.key.isin(locked_keys)]
    need = min(AUDIT_SIZE-len(locked_keys),len(remaining))
    if need > 0:
        required = balanced_pick(remaining,need,seed=2026)
        lock["records"].extend(dict(key=r.key,scope=r.scope,dataset=r.dataset,pose=r.pose_label,
            view=r.view_label,fingerprint=records[r.key]["fingerprint"]) for r in required.itertuples(index=False))
    atomic_json(lockpath,lock)
    rows = []
    for a in lock["records"]:
        r = records[a["key"]]
        manual = session.records.get(a["key"])
        valid = bool(manual and manual.get("review_sha256")==r.get("review_sha256"))
        agrees = bool(valid and session.eligible(manual)
                       and manual["pose"]==r["pose"] and manual["view"]==r["view"])
        rows.append(dict(**a,reviewed=valid,agrees=agrees))
    audit = pd.DataFrame(rows,columns=["key","scope","dataset","pose","view","fingerprint","reviewed","agrees"])
    audit.to_csv(Path(metrics_dir)/AUDIT,index=False)
    count = len(audit)
    done = int(audit.reviewed.sum())
    agrees = int(audit.agrees.sum())
    machine_selected = int(combined.selection_review_source.eq("automatic_screen").sum())
    # A fully manually reviewed sample does not depend on machine screening.
    audit_met = machine_selected==0 or (count>=min(AUDIT_SIZE,len(subset)) and count>0
                       and done==count and agrees/count>=AUDIT_MIN_AGREEMENT)
    return dict(automatic_audit_required=count,automatic_audit_reviewed=done,
                automatic_audit_agreement=agrees/count if count else 1.,
                automatic_audit_met=bool(audit_met))


def panel_suggestions(session):
    table = review_suggestions(session)
    records = read_json(session.directory/CACHE,{"records":{}})["records"]
    for field in ("alignment","visibility","plane","bilateral","notes","status"):
        table["screen_"+field] = table.key.map(lambda k: records.get(k,{}).get(field,""))
    return table
