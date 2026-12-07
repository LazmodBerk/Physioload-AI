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
