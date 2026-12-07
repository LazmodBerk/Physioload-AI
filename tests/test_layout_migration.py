from pathlib import Path

from physioload.layout_migration import migrate_layout


def test_layout_migration_is_dry_run_then_non_destructive(tmp_path: Path):
    source = tmp_path / "data" / "v1" / "interim" / "static_frames.csv"
    source.parent.mkdir(parents=True)
    source.write_text("image_id\nexample\n", encoding="utf-8")
    dry = migrate_layout(tmp_path)
    destination = tmp_path / "data" / "interim" / "v1" / "static_frames.csv"
    assert [record.status for record in dry] == ["would_copy"]
    assert not destination.exists()
    applied = migrate_layout(tmp_path, apply=True)
    assert [record.status for record in applied] == ["copied"]
    assert destination.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert source.exists()
    assert [record.status for record in migrate_layout(tmp_path, apply=True)] == ["already_identical"]


def test_layout_migration_never_overwrites_conflict(tmp_path: Path):
    source = tmp_path / "users" / "berk-can" / "outputs" / "v1" / "metrics" / "result.csv"
    destination = tmp_path / "users" / "berk-can" / "outputs" / "metrics" / "v1" / "result.csv"
    source.parent.mkdir(parents=True)
    destination.parent.mkdir(parents=True)
    source.write_text("old", encoding="utf-8")
    destination.write_text("new", encoding="utf-8")
    records = migrate_layout(tmp_path, apply=True)
    assert [record.status for record in records] == ["conflict"]
    assert destination.read_text(encoding="utf-8") == "new"


def test_migrate_review_into_existing_figures_category(tmp_path):
    old = tmp_path / "data" / "v1" / "reference_review" / "example.jpg"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"example")
    new = tmp_path / "users" / "berk-can" / "outputs" / "figures" / "v1" / "reference_review" / "example.jpg"
    records = migrate_layout(tmp_path, apply=True)
    assert len(records) == 1 and records[0].status == "copied"
    assert new.read_bytes() == old.read_bytes()
    assert old.exists()


def test_migrate_pose_checkpoint_preserves_run_identity(tmp_path: Path):
    old = tmp_path / "data/v1/interim/engineering_prevalidation_x/pose_checkpoint/batch.json"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"fixture")
    records = migrate_layout(tmp_path, apply=True)
    assert not any(r.status == "conflict" for r in records)
    assert (tmp_path / "users/berk-can/models/checkpoints/v1/engineering_prevalidation_x/pose_checkpoint/batch.json").read_bytes() == b"fixture"
    assert old.exists()
