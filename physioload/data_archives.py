"""Stage licensed dataset archives from persistent storage into a local cache."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from physioload.terminal import tqdm, run_streamed

from physioload.data import RAW_DATASET_DIRECTORIES

ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz")
ARCHIVE_MANIFEST = ".physioload-archive.json"


@dataclass(frozen=True)
class StagedDataset:
    dataset: str
    archive: Path
    directory: Path
    sha256: str
    reused: bool


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream, tqdm(total=path.stat().st_size, desc=f"SHA-256 | {path.name}", unit="B", unit_scale=True, unit_divisor=1024, mininterval=1.0) as bar:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
            bar.update(len(chunk))
    return digest.hexdigest()


def _archive_dataset(path: Path) -> str | None:
    name = path.name.lower()
    for suffix in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True):
        if name.endswith(suffix):
            candidate = name[: -len(suffix)]
            return candidate if candidate in RAW_DATASET_DIRECTORIES else None
    return None


def discover_dataset_archives(archive_root: Path) -> dict[str, Path]:
    """Find one canonically named archive per supported dataset."""

    discovered: dict[str, Path] = {}
    if not archive_root.is_dir():
        return discovered
    for path in sorted(archive_root.iterdir()):
        dataset = _archive_dataset(path) if path.is_file() else None
        if dataset is None:
            continue
        if dataset in discovered:
            raise ValueError(
                f"multiple archives found for {dataset}: {discovered[dataset].name}, {path.name}"
            )
        discovered[dataset] = path
    return discovered


def _expected_sha256(archive: Path) -> str | None:
    sidecar = archive.with_name(archive.name + ".sha256")
    if not sidecar.exists():
        return None
    value = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"invalid SHA-256 sidecar: {sidecar}")
    return value


def _validate_members(source: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in tqdm(iter(source), desc="TAR güvenlik taraması", unit="üye", mininterval=1.0):
        members.append(member)
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts or "\\" in member.name:
            raise ValueError(f"unsafe archive path: {member.name!r}")
        if member.issym() or member.islnk():
            raise ValueError(f"archive links are not allowed: {member.name!r}")
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"unsupported archive member: {member.name!r}")
    return members


def _read_manifest(directory: Path) -> dict | None:
    path = directory / ARCHIVE_MANIFEST
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def stage_dataset_archive(
    archive: Path,
    *,
    dataset: str,
    raw_root: Path,
    cache_root: Path,
    delete_local_archive_after_extract: bool = False,
) -> StagedDataset:
    """Copy an archive locally, verify it, and safely extract it once."""

    if dataset not in RAW_DATASET_DIRECTORIES:
        raise ValueError(f"unsupported dataset directory: {dataset!r}")
    archive = archive.expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)

    local_archives = cache_root.expanduser().resolve() / "archives"
    local_archives.mkdir(parents=True, exist_ok=True)
    local_archive = local_archives / archive.name
    same_local_archive = local_archive == archive
    source_stat = archive.stat()
    local_stat = local_archive.stat() if local_archive.is_file() else None
    needs_copy = not same_local_archive and (
        local_stat is None
        or local_stat.st_size != source_stat.st_size
        or local_stat.st_mtime_ns != source_stat.st_mtime_ns
    )
    if needs_copy:
        temporary_copy = local_archive.with_suffix(local_archive.suffix + ".partial")
        print(f"Drive arşivi runtime diskine kopyalanıyor: {archive}", flush=True)
        print(f"Arşiv boyutu: {source_stat.st_size / 1024**3:.2f} GiB", flush=True)
        if shutil.which("rsync"):
            run_streamed([
                "rsync", "-ah", "--partial", "--progress",
                str(archive), str(temporary_copy),
            ])
        else:
            with archive.open("rb") as source, temporary_copy.open("wb") as target, tqdm(total=source_stat.st_size, desc=f"Kopyala | {archive.name}", unit="B", unit_scale=True, unit_divisor=1024, mininterval=1.0) as bar:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    target.write(chunk)
                    bar.update(len(chunk))
            shutil.copystat(archive, temporary_copy)
        if temporary_copy.stat().st_size != source_stat.st_size:
            raise OSError(f"yerel arşiv kopyası eksik: {archive.name}")
        os.replace(temporary_copy, local_archive)
        print(f"Kopyalama tamamlandı: {archive.name}", flush=True)

    print(f"SHA-256 doğrulanıyor: {local_archive.name}", flush=True)
    digest = sha256_file(local_archive)
    expected = _expected_sha256(archive)
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch for {archive.name}: expected {expected}, got {digest}")

    destination = raw_root.expanduser().resolve() / dataset
    previous = _read_manifest(destination)
    if previous is not None:
        if previous.get("sha256") == digest:
            return StagedDataset(dataset, archive, destination, digest, True)
        raise ValueError(
            f"cached {dataset} data was created from a different archive; "
            "use a new PHYSIOLOAD_DATA_CACHE or remove only this local cache"
        )
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"unmanaged non-empty dataset cache: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dataset}-", dir=destination.parent) as temp_name:
        temporary_directory = Path(temp_name)
        with tarfile.open(local_archive, mode="r:*") as source:
            print(f"TAR güvenlik taraması: {dataset}", flush=True)
            members = _validate_members(source)
            filter_arguments = (
                {"filter": "fully_trusted"}
                if "filter" in inspect.signature(source.extractall).parameters
                else {}
            )
            print(f"TAR çıkarılıyor: {dataset} ({len(members)} üye)", flush=True)
            source.extractall(temporary_directory, members=tqdm(members, desc=f"Çıkar | {dataset}", unit="üye", mininterval=1.0), **filter_arguments)
        manifest = {
            "dataset": dataset,
            "archive_name": archive.name,
            "sha256": digest,
            "source": str(archive),
        }
        (temporary_directory / ARCHIVE_MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if destination.exists():
            destination.rmdir()
        os.replace(temporary_directory, destination)

    if delete_local_archive_after_extract:
        local_archive.unlink(missing_ok=True)

    return StagedDataset(dataset, archive, destination, digest, False)


def stage_available_dataset_archives(
    archive_root: Path,
    *,
    raw_root: Path,
    cache_root: Path,
    delete_local_archives_after_extract: bool = False,
) -> list[StagedDataset]:
    """Stage every supported archive found in ``archive_root``."""

    return [
        stage_dataset_archive(
            archive,
            dataset=dataset,
            raw_root=raw_root,
            cache_root=cache_root,
            delete_local_archive_after_extract=delete_local_archives_after_extract,
        )
        for dataset, archive in discover_dataset_archives(archive_root).items()
    ]
