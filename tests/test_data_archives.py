from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from physioload.data_archives import (
    discover_dataset_archives,
    stage_dataset_archive,
)


def _write_tar(path: Path, name: str = "subject/frame.txt", content: bytes = b"frame") -> None:
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))


def test_discovers_canonical_archive_names(tmp_path: Path):
    _write_tar(tmp_path / "mpi_inf_3dhp.tar")
    _write_tar(tmp_path / "unrelated.tar")
    assert discover_dataset_archives(tmp_path) == {"mpi_inf_3dhp": tmp_path / "mpi_inf_3dhp.tar"}


def test_stages_archive_locally_and_reuses_matching_cache(tmp_path: Path):
    archive = tmp_path / "drive" / "mpi_inf_3dhp.tar"
    archive.parent.mkdir()
    _write_tar(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(digest + "\n", encoding="utf-8")

    raw_root = tmp_path / "local" / "data" / "raw"
    cache_root = tmp_path / "local"
    first = stage_dataset_archive(
        archive, dataset="mpi_inf_3dhp", raw_root=raw_root, cache_root=cache_root
    )
    second = stage_dataset_archive(
        archive, dataset="mpi_inf_3dhp", raw_root=raw_root, cache_root=cache_root
    )

    assert (first.directory / "subject" / "frame.txt").read_bytes() == b"frame"
    assert (cache_root / "archives" / archive.name).is_file()
    assert first.sha256 == digest
    assert first.reused is False
    assert second.reused is True


def test_rejects_path_traversal(tmp_path: Path):
    archive = tmp_path / "fit3d.tar"
    _write_tar(archive, name="../outside.txt")
    with pytest.raises(ValueError, match="unsafe archive path"):
        stage_dataset_archive(
            archive,
            dataset="fit3d",
            raw_root=tmp_path / "raw",
            cache_root=tmp_path / "cache",
        )
    assert not (tmp_path / "outside.txt").exists()


def test_rejects_changed_archive_over_existing_cache(tmp_path: Path):
    archive = tmp_path / "human36m.tar"
    _write_tar(archive, content=b"one")
    arguments = {
        "dataset": "human36m",
        "raw_root": tmp_path / "raw",
        "cache_root": tmp_path / "cache",
    }
    stage_dataset_archive(archive, **arguments)
    _write_tar(archive, content=b"two")
    with pytest.raises(ValueError, match="different archive"):
        stage_dataset_archive(archive, **arguments)


def test_can_delete_local_archive_after_successful_extract(tmp_path: Path):
    archive = tmp_path / "cache" / "archives" / "mpi_inf_3dhp.tar"
    archive.parent.mkdir(parents=True)
    _write_tar(archive)

    staged = stage_dataset_archive(
        archive,
        dataset="mpi_inf_3dhp",
        raw_root=tmp_path / "raw",
        cache_root=tmp_path / "cache",
        delete_local_archive_after_extract=True,
    )

    assert (staged.directory / "subject" / "frame.txt").is_file()
    assert not archive.exists()
