import pandas as pd
from types import SimpleNamespace
from physioload.runtime_cache import ResumableCsvBatches, ResumableTableBatches
from physioload.risk_profiles import risk_profile
from physioload.integration_scenarios import controlled_pipeline_scenarios
from physioload.study_run import study_experiment_id

def test_table_checkpoint_is_atomic_and_signature_scoped(tmp_path):
    first=ResumableTableBatches(tmp_path,signature={"seed":42},flush_every=1)
    first.append("job",{"frames":[{"x":1}],"audit":[{"ok":True}]})
    restored=ResumableTableBatches(tmp_path,signature={"seed":42})
    assert restored.completed_jobs=={"job"}
    assert restored.load("frames").iloc[0].x==1
    assert bool(restored.load("audit").iloc[0].ok)
    assert not ResumableTableBatches(tmp_path,signature={"seed":43}).completed_jobs

def test_pose_checkpoint_signature(tmp_path):
    first=ResumableCsvBatches(tmp_path,signature={"weight":"A"})
    first.append([{"x":1}],["job"])
    assert ResumableCsvBatches(tmp_path,signature={"weight":"A"}).completed_jobs=={"job"}
    assert not ResumableCsvBatches(tmp_path,signature={"weight":"B"}).completed_jobs

def test_profiles_and_controlled_geometry():
    assert risk_profile("mediapipe","left_knee_angle")["A3"]==("C","V","B","G","U")
    assert risk_profile("rtmpose","left_knee_angle")["A3"]==("C","B","G","U")
    result=controlled_pipeline_scenarios()
    assert result.status_matches.all() and result.reason_matches.all()

def test_experiment_identity_tracks_selection(tmp_path,monkeypatch):
    for key in ("PHYSIOLOAD_STATIC_PROTOCOL","PHYSIOLOAD_QUALITY_PROTOCOL","PHYSIOLOAD_VERIFIED_LOAD_MAP"):
        monkeypatch.delenv(key,raising=False)
    env=SimpleNamespace(processed_dir=tmp_path)
    selection=tmp_path/"prevalidation_selection.csv"
    selection.write_text("a")
    (tmp_path/"prevalidation_reference_landmarks.csv").write_text("b")
    first=study_experiment_id(env,"engineering_design")
    selection.write_text("c")
    assert study_experiment_id(env,"engineering_design")!=first
