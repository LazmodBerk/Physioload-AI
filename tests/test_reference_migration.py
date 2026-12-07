import pandas as pd
import pytest
from physioload.reference_migration import migrate_tables
from physioload.reference_projection import PREVIOUS_MAPPING_REVISION, REFERENCE_MAPPING_REVISION

def fixture():
    frames = pd.DataFrame([dict(image_id=k, sample_frame=0, dataset=d, split="train",
                  reference_mapping_revision=PREVIOUS_MAPPING_REVISION, reference_verified=True)
                  for k,d in [("mpi","MPI-INF-3DHP"),("fit","Fit3D")]])
    refs = pd.DataFrame([dict(image_id=k,sample_frame=0,landmark=side+"_knee",x=x,y=0,
                        observed=True,reference_mapping_revision=PREVIOUS_MAPPING_REVISION)
                        for k in ["mpi","fit"] for side,x in [("left",10),("right",20)]])
    return frames, refs

def test_migration_swaps_mpi_only_and_is_idempotent():
    frames, refs = fixture()
    updated, mapped = migrate_tables(frames, refs)
    coords = mapped.set_index(["image_id","landmark"]).x
    assert coords["mpi","left_knee"] == 20
    assert coords["fit","left_knee"] == 10
    assert updated.reference_mapping_revision.eq(REFERENCE_MAPPING_REVISION).all()
    assert not updated.reference_verified.any()
    assert migrate_tables(updated,mapped)[1].equals(mapped)
    assert frames.reference_verified.all()

def test_migration_rejects_test_partition():
    frames, refs = fixture()
    frames.loc[0,"split"] = "test"
    with pytest.raises(ValueError, match="engineering pilot"):
        migrate_tables(frames, refs)
