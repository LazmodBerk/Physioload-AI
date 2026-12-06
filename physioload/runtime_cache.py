"""Runtime-local preprocessing with resumable, Drive-friendly checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from physioload.static_selection import select_static_frames


class ResumableCsvBatches:
    """Immutable compressed CSV batches plus an atomic completed-job index."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"
        state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}
        self.completed_jobs = set(state.get("completed_jobs", []))

    def append(self, rows: list[dict], completed_jobs: Iterable[str]) -> None:
        jobs = list(completed_jobs)
        if not jobs:
            return
        if rows:
            existing = sorted(self.directory.glob("part_*.csv.gz"))
            target = self.directory / f"part_{len(existing):06d}.csv.gz"
            temporary = target.with_suffix(target.suffix + ".partial")
            pd.DataFrame(rows).to_csv(temporary, index=False, compression="gzip")
            temporary.replace(target)
        self.completed_jobs.update(jobs)
        _atomic_json(self.state_path, {"completed_jobs": sorted(self.completed_jobs)})

    def load(self) -> pd.DataFrame:
        parts = [pd.read_csv(path) for path in sorted(self.directory.glob("part_*.csv.gz"))]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def restore_frame_parts(checkpoint_dir: Path, local_image_dir: Path) -> int:
    """Restore immutable frame bundles from persistent storage to runtime disk."""

    local_image_dir.mkdir(parents=True, exist_ok=True)
    restored = 0
    for archive in sorted((checkpoint_dir / "frame_parts").glob("part_*.tar")):
        with tarfile.open(archive, "r") as handle:
            for member in handle.getmembers():
                if not member.isfile() or Path(member.name).name != member.name:
                    raise ValueError(f"unsafe frame bundle member: {member.name}")
                target = local_image_dir / member.name
                if not target.exists():
                    extracted = handle.extractfile(member)
                    if extracted is None:
                        raise OSError(f"frame bundle member could not be read: {member.name}")
                    temporary = target.with_suffix(target.suffix + ".partial")
                    with temporary.open("wb") as stream:
                        shutil.copyfileobj(extracted, stream)
                    temporary.replace(target)
                    restored += 1
    return restored


def _bundle_new_frames(paths: Iterable[Path], checkpoint_dir: Path) -> Path | None:
    unique = sorted({Path(path) for path in paths if Path(path).is_file()})
    if not unique:
        return None
    parts_dir = checkpoint_dir / "frame_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(parts_dir.glob("part_*.tar"))
    target = parts_dir / f"part_{len(existing):06d}.tar"
    temporary = target.with_suffix(".tar.partial")
    with tarfile.open(temporary, "w") as handle:
        for path in unique:
            handle.add(path, arcname=path.name, recursive=False)
    temporary.replace(target)
    return target


def _video_candidates(path: str, stride: int) -> list[tuple[int, np.ndarray, float]]:
    capture = cv2.VideoCapture(path)
    indices: list[int] = []
    gray: list[np.ndarray] = []
    index = 0
    while capture.isOpened():
        ok = capture.grab()
        if not ok:
            break
        if index % stride == 0:
            ok, frame = capture.retrieve()
            if ok:
                indices.append(index)
                gray.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120)))
        index += 1
    capture.release()
    if len(indices) < 5:
        return []
    activity = np.r_[
        np.nan,
        [np.mean(cv2.absdiff(gray[i - 1], gray[i])) for i in range(1, len(gray))],
    ]
    selected = select_static_frames(
        activity,
        frame_indices=np.asarray(indices),
        window=min(5, len(indices)),
        quantile=0.25,
    )
    capture = cv2.VideoCapture(path)
    output: list[tuple[int, np.ndarray, float]] = []
    for selected_index in selected.frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(selected_index))
        ok, frame = capture.read()
        if ok:
            output.append((int(selected_index), frame, float(selected.threshold)))
    capture.release()
    return output


def run_static_frame_selection(
    inventory: pd.DataFrame,
    *,
    local_image_dir: Path,
    checkpoint_dir: Path,
    stride: int = 10,
    max_trials: int = 0,
    checkpoint_every: int = 25,
) -> pd.DataFrame:
    """Select real static frames, checkpointing batches and large files safely.

    JPEGs are written to the fast runtime disk. Every checkpoint packs only the
    newly selected JPEGs into one TAR on persistent storage, avoiding thousands
    of individual Drive writes. Completed work is restored and skipped on rerun.
    """

    if stride < 1 or checkpoint_every < 1:
        raise ValueError("stride and checkpoint_every must be positive")
    local_image_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    restored = restore_frame_parts(checkpoint_dir, local_image_dir)
    if restored:
        print(f"Runtime diskine {restored} seçilmiş kare geri yüklendi.")

    rows_path = checkpoint_dir / "selected_rows.csv"
    state_path = checkpoint_dir / "state.json"
    rows = pd.read_csv(rows_path).to_dict("records") if rows_path.exists() else []
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state and state.get("stride") != stride:
        raise ValueError(
            "Mevcut statik seçim checkpoint'i farklı frame stride ile üretildi; "
            "yeni işlenmiş veri sürümü kullanın."
        )
    completed = set(state.get("completed_jobs", []))
    pending_paths: list[Path] = []
    pending_jobs: list[str] = []
    started = time.monotonic()

    videos = inventory[inventory.source_kind == "video"]
    if max_trials > 0:
        videos = videos.head(max_trials)
    image_groups = list(
        inventory[inventory.source_kind == "image"].groupby(
            ["dataset", "subject_id", "trial_id", "camera_id"], dropna=False
        )
    )
    jobs_total = len(videos) + len(image_groups)
    jobs_done_at_start = len(completed)

    def checkpoint(force: bool = False) -> None:
        nonlocal pending_paths, pending_jobs
        if not pending_jobs or (not force and len(pending_jobs) < checkpoint_every):
            return
        _bundle_new_frames(pending_paths, checkpoint_dir)
        completed.update(pending_jobs)
        _atomic_csv(rows_path, pd.DataFrame(rows))
        _atomic_json(
            state_path,
            {
                "completed_jobs": sorted(completed),
                "stride": stride,
                "selection": "grayscale_frame_difference_q25_window5",
            },
        )
        elapsed = max(time.monotonic() - started, 1e-6)
        session_done = len(completed) - jobs_done_at_start
        remaining = max(jobs_total - len(completed), 0)
        eta_minutes = remaining * elapsed / max(session_done, 1) / 60
        print(
            f"İlerleme: {len(completed)}/{jobs_total} iş; "
            f"bu oturum {elapsed / 60:.1f} dk; tahmini kalan {eta_minutes:.1f} dk"
        )
        pending_paths = []
        pending_jobs = []

    for row in videos.itertuples(index=False):
        job = f"video::{row.image_id}"
        if job in completed:
            continue
        for frame_index, frame, threshold in _video_candidates(str(row.image_path), stride):
            name = hashlib.sha256(f"{row.image_id}:{frame_index}".encode()).hexdigest()[:20] + ".jpg"
            target = local_image_dir / name
            if not cv2.imwrite(str(target), frame):
                raise OSError(f"selected frame could not be written: {target}")
            payload = row._asdict()
            payload.update(
                {
                    "static_frame_path": str(target),
                    "selected_frame_index": frame_index,
                    "static_threshold": threshold,
                    "selection_method": "grayscale_frame_difference",
                }
            )
            rows.append(payload)
            pending_paths.append(target)
        pending_jobs.append(job)
        checkpoint()

    for key, group in image_groups:
        job = "images::" + "::".join(map(str, key))
        if job in completed:
            continue
        group = group.sort_values("frame_index")
        thumbs: list[np.ndarray] = []
        valid_rows = []
        for row in group.itertuples(index=False):
            image = cv2.imread(str(row.image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                thumbs.append(cv2.resize(image, (160, 120)))
                valid_rows.append(row)
        if len(valid_rows) == 1:
            chosen = [(valid_rows[0], np.nan, "provided_still_image")]
        elif len(valid_rows) >= 5:
            activity = np.r_[
                np.nan,
                [np.mean(cv2.absdiff(thumbs[i - 1], thumbs[i])) for i in range(1, len(thumbs))],
            ]
            frame_numbers = np.asarray([int(row.frame_index) for row in valid_rows])
            selection = select_static_frames(
                activity,
                frame_indices=frame_numbers,
                window=min(5, len(valid_rows)),
                quantile=0.25,
            )
            by_frame = {int(row.frame_index): row for row in valid_rows}
            chosen = [
                (by_frame[int(index)], float(selection.threshold), "image_sequence_difference")
                for index in selection.frame_indices
            ]
        else:
            chosen = []
        for row, threshold, method in chosen:
            payload = row._asdict()
            payload.update(
                {
                    "static_frame_path": row.image_path,
                    "selected_frame_index": row.frame_index,
                    "static_threshold": threshold,
                    "selection_method": method,
                }
            )
            rows.append(payload)
        pending_jobs.append(job)
        checkpoint()
    checkpoint(force=True)

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("Hiç statik kare üretilemedi.")
    result = result.drop_duplicates(
        subset=["image_id", "selected_frame_index", "selection_method"], keep="last"
    ).reset_index(drop=True)
    video_mask = result.selection_method.eq("grayscale_frame_difference")
    result.loc[video_mask, "static_frame_path"] = result.loc[video_mask, "static_frame_path"].map(
        lambda value: str(local_image_dir / Path(str(value)).name)
    )
    missing = [path for path in result.loc[video_mask, "static_frame_path"] if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"checkpoint içindeki {len(missing)} video karesi geri yüklenemedi")
    return result
