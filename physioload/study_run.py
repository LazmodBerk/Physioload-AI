"""Experiment identity prevents mixing pilot/main and changed inputs inside v1."""
import hashlib
import json
import os
from pathlib import Path

def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def study_experiment_id(env, mode):
    if mode not in {"engineering_design","main"}:
        raise ValueError("PHYSIOLOAD_STUDY_MODE must be engineering_design or main")
    if mode=="engineering_design":
        paths=[env.processed_dir/"prevalidation_selection.csv", env.processed_dir/"prevalidation_reference_landmarks.csv"]
    else:
        from physioload.main_study import validate_main_inputs
        validate_main_inputs(env)
        paths=[env.processed_dir/"main_selection.csv",env.processed_dir/"main_reference_landmarks.csv",env.processed_dir/"main_selection_status.json"]
        frozen=os.environ.get("PHYSIOLOAD_FROZEN_QUALITY_LOCK","").strip()
        if not frozen:
            raise ValueError("PHYSIOLOAD_FROZEN_QUALITY_LOCK: approved development lock required before main inference")
        paths.append(Path(frozen))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}; run 02 first")
    identity={str(p.name):digest_file(p) for p in paths}
    for key in ("PHYSIOLOAD_STATIC_PROTOCOL","PHYSIOLOAD_QUALITY_PROTOCOL","PHYSIOLOAD_VERIFIED_LOAD_MAP"):
        value=os.environ.get(key,"").strip()
        identity[key]=digest_file(value) if value else None
    from physioload.risk_profiles import RISK_PROTOCOL_REVISION
    identity["risk_protocol_revision"] = RISK_PROTOCOL_REVISION
    if mode == "engineering_design":
        from physioload.design_reporting import DESIGN_REVISION
        identity["design_revision"] = DESIGN_REVISION
    identity["mode"]=mode
    identity["research_revision"]="main_evidence_frozen_v3"
    if getattr(env, "root", None) is not None:
        from physioload_env import require_git_commit
        identity["git_commit"] = require_git_commit(env.root)
    prefix="engineering_prevalidation" if mode=="engineering_design" else "main"
    return prefix+"_"+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]

def model_weight_identity(models):
    # Hash actual cached artifacts; absent identity is not silently a verified digest.
    result={}
    for backend, model in models.items():
        paths=[]
        if backend=="mediapipe":
            path=getattr(model,"model_path",Path.home()/".cache/physioload/models/pose_landmarker_heavy.task")
            if Path(path).is_file():
                paths=[Path(path)]
        else:
            cache=Path.home()/".cache"
            for root in (cache/"rtmlib",cache/"torch/hub/checkpoints",cache/"physioload/models"):
                if root.exists():
                    paths.extend(p for p in root.rglob("*.onnx") if p.is_file())
        result[backend]={"provider":"cpu","artifact_sha256":{str(p):digest_file(p) for p in sorted(set(paths))},
                         "identity_status":"cached_artifacts_hashed" if paths else "weight_identity_unavailable"}
    return result
