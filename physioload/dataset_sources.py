"""Licensed dataset archive discovery, safe extraction and media inventory.

The module never downloads or redistributes dataset bytes.  Archives must be
available through the user's mounted Drive or an explicitly configured path.
"""

from __future__ import annotations

import os
import re
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArchiveSpec:
    dataset: str
    filename: str
    drive_file_id: str
    expected_size: int
    compression: str


ARCHIVE_SPECS = (
    ArchiveSpec("MPI-INF-3DHP", "mpi_inf_3dhp.tar", "1DSonlpYcDIgB2B_1B4syUSjR3enUMwOp", 16037800448, "tar"),
    ArchiveSpec("Fit3D", "fit3d.tar.gz", "1U3QprBNR_CIpNe_fRazmg52q9IMoNkYx", 19806401788, "tar.gz"),
)

MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".avi", ".mp4", ".mov", ".mkv"}
REFERENCE_NAMES = {"annot.mat", "annotations.mat", "camera.calibration", "cameras.json"}


def locate_archives(search_roots: list[Path]) -> dict[str, Path]:
    """Locate each configured archive without downloading it."""

    found: dict[str, Path] = {}
    explicit = os.environ.get("PHYSIOLOAD_DATASET_ARCHIVE_ROOT", "").strip()
    roots = ([Path(explicit).expanduser()] if explicit else []) + [Path(root) for root in search_roots]
    for spec in ARCHIVE_SPECS:
        candidates: list[Path] = []
        for root in roots:
            if not root.exists():
                continue
            direct = root / spec.filename
            if direct.is_file():
                candidates.append(direct)
            for subdir in ("data/archives", "archives", "dataset_archives"):
                candidate = root / subdir / spec.filename
                if candidate.is_file():
                    candidates.append(candidate)
        if candidates:
            found[spec.dataset] = candidates[0].resolve()
    return found


def verify_archive(path: Path, spec: ArchiveSpec, *, size_tolerance: int = 0) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if abs(size - spec.expected_size) > size_tolerance:
        raise ValueError(
            f"archive size mismatch for {spec.dataset}: expected {spec.expected_size}, got {size}"
        )
    if not tarfile.is_tarfile(path):
        raise ValueError(f"not a readable tar archive: {path}")
    return {**asdict(spec), "path": str(path.resolve()), "verified_size": size}


def _component(pattern: str, parts: tuple[str, ...], default: str) -> str:
    regex = re.compile(pattern, re.IGNORECASE)
    for part in reversed(parts):
        match = regex.search(part)
        if match:
            return match.group(0)
    return default


def build_media_inventory(dataset: str, root: Path, *, license_evidence: str) -> list[dict]:
    """Index extracted image sequences and videos without decoding all frames."""

    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not license_evidence.strip():
        raise ValueError("license_evidence must identify the verified access record")
    references: dict[Path, list[Path]] = {}
    cameras: dict[Path, list[Path]] = {}
    for path in root.rglob("*"):
        if path.is_file() and (path.name.lower() in REFERENCE_NAMES or path.suffix.lower() in {".cdf", ".mat", ".json"}):
            is_camera = "camera" in path.name.lower() or "calibration" in path.name.lower()
            if not is_camera:
                references.setdefault(path.parent, []).append(path)
            if is_camera:
                cameras.setdefault(path.parent, []).append(path)

    rows: list[dict] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        subject = _component(r"(?:subject|subj|s)[_-]?\d+", parts, "unknown_subject")
        trial = _component(r"(?:sequence|seq|trial|action)[_-]?\w+", parts, path.parent.name)
        camera = _component(r"(?:camera|cam|video|img)[_-]?\d+", parts, "unknown_camera")
        frame_match = re.search(r"(\d+)(?=\.[^.]+$)", path.name)
        source_kind = "video" if path.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"} else "image"
        frame_index = int(frame_match.group(1)) if frame_match and source_kind == "image" else None
        reference = ""
        camera_path = ""
        for parent in (path.parent, *path.parents):
            candidates = references.get(parent)
            if candidates:
                reference = str(sorted(candidates, key=lambda p: (
                    0 if any(token in p.name.lower() for token in ("annot", "joint", "pose")) else 1,
                    p.name.lower(),
                ))[0])
                break
            if parent == root:
                break
        for parent in (path.parent, *path.parents):
            candidates = cameras.get(parent)
            if candidates:
                camera_path = str(sorted(candidates)[0])
                break
            if parent == root:
                break
        media_id = f"{dataset.lower().replace('-', '_')}::{relative.as_posix()}"
        qualified_subject = f"{dataset}::{subject}"
        qualified_trial = f"{dataset}::{subject}::{trial}"
        rows.append({
            "image_id": media_id,
            "dataset": dataset,
            "subject_id": qualified_subject,
            "trial_id": qualified_trial,
            "camera_id": camera,
            "frame_index": frame_index,
            "image_path": str(path),
            "source_kind": source_kind,
            "pose_label": "unknown",
            "view_label": "unknown",
            "reference_path": reference,
            "camera_path": camera_path,
            "reference_role": "evaluation_only",
            "static_eligibility": True,
            "license_evidence": license_evidence,
        })
    return rows
