import io
import tarfile

from physioload.dataset_sources import ArchiveSpec, build_media_inventory, verify_archive


def _archive(path, name="dataset/file.txt"):
    with tarfile.open(path, "w") as tar:
        payload = b"ok"
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))


def test_archive_metadata_and_tar_structure_are_verified(tmp_path):
    archive = tmp_path / "data.tar"
    _archive(archive)
    spec = ArchiveSpec("demo", "data.tar", "drive-id", archive.stat().st_size, "tar")
    result = verify_archive(archive, spec)
    assert result["verified_size"] == archive.stat().st_size


def test_media_inventory_qualifies_dataset_subject_and_trial(tmp_path):
    media = tmp_path / "S1" / "Seq1" / "video_0.avi"
    media.parent.mkdir(parents=True)
    media.touch()
    rows = build_media_inventory("MPI-INF-3DHP", tmp_path, license_evidence="approved-record")
    assert rows[0]["subject_id"] == "MPI-INF-3DHP::S1"
    assert rows[0]["trial_id"].startswith("MPI-INF-3DHP::S1::Seq1")
    assert rows[0]["camera_id"] == "video_0"
