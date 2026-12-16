"""Storage aliases that do not change scientific experiment identities.

This module intentionally has no dependency on the scientific package.  Active
notebooks can copy/import it before checking out the pinned experiment commit.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
from typing import Any


LOGICAL_DATA_VERSION = "v1_design_extended"
PHYSICAL_DATA_VERSION = "design_final"
LOGICAL_EXPERIMENT_ID = "engineering_prevalidation_da9b41bb475921df"
PHYSICAL_EXPERIMENT_FOLDER = "four_model_pilot"
LOGICAL_BENCHMARK_ID = "extended_model_benchmark_94039183260eafaf"
PHYSICAL_BENCHMARK_FOLDER = "four_model_inference"
STORAGE_IDENTITY_FILENAME = "storage_identity.json"

_SNAKE_CASE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_DISALLOWED_NAME_PARTS = re.compile(r"(?:^|_)(?:19|20)\d{2}(?:_|$)|(?:^|_)v\d+(?:_|$)")


def physical_data_version(logical_version: str) -> str:
    if logical_version == LOGICAL_DATA_VERSION:
        return PHYSICAL_DATA_VERSION
    prefix = LOGICAL_DATA_VERSION + "_"
    if logical_version.startswith(prefix):
        return validate_new_design_version(logical_version)
    return logical_version


def validate_new_design_version(logical_version: str) -> str:
    """Require a separate data namespace before any new design writes."""
    prefix = LOGICAL_DATA_VERSION + "_"
    if not logical_version.startswith(prefix):
        raise ValueError("new design requires PHYSIOLOAD_PROCESSED_VERSION=v1_design_extended_<name>")
    name = _validate_physical_name(logical_version[len(prefix):])
    if name in {PHYSICAL_DATA_VERSION, PHYSICAL_EXPERIMENT_FOLDER, PHYSICAL_BENCHMARK_FOLDER}:
        raise ValueError("completed design folder names are reserved")
    return name


def require_saved_files(paths) -> None:
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("saved design artifacts missing: " + "; ".join(missing))


def _validate_physical_name(value: str) -> str:
    if not _SNAKE_CASE.fullmatch(value):
        raise ValueError("physical storage folder must be short English snake_case")
    if _DISALLOWED_NAME_PARTS.search(value) or re.search(r"[a-f0-9]{12,}", value):
        raise ValueError("physical storage folder must not contain a year, version, or hash")
    return value


def physical_experiment_folder(logical_id: str, *, resume_current: bool) -> str:
    if resume_current:
        if logical_id != LOGICAL_EXPERIMENT_ID:
            raise RuntimeError(f"resume mode expected {LOGICAL_EXPERIMENT_ID}; found {logical_id}")
        return PHYSICAL_EXPERIMENT_FOLDER
    if logical_id == LOGICAL_EXPERIMENT_ID:
        raise RuntimeError("completed design identity is read-only; use resume mode")
    requested = os.environ.get("PHYSIOLOAD_NEW_EXPERIMENT_FOLDER", "").strip()
    if not requested:
        raise RuntimeError(
            "new experiment mode requires PHYSIOLOAD_NEW_EXPERIMENT_FOLDER"
        )
    if requested in {PHYSICAL_EXPERIMENT_FOLDER, PHYSICAL_BENCHMARK_FOLDER, PHYSICAL_DATA_VERSION}:
        raise ValueError("completed design folder names are reserved")
    return _validate_physical_name(requested)


def physical_benchmark_folder(logical_id: str, *, resume_current: bool) -> str:
    if resume_current:
        if logical_id != LOGICAL_BENCHMARK_ID:
            raise RuntimeError(f"resume mode expected {LOGICAL_BENCHMARK_ID}; found {logical_id}")
        return PHYSICAL_BENCHMARK_FOLDER
    if logical_id == LOGICAL_BENCHMARK_ID:
        raise RuntimeError("completed benchmark identity is read-only; use resume mode")
    requested = os.environ.get("PHYSIOLOAD_NEW_BENCHMARK_FOLDER", "").strip()
    if not requested:
        raise RuntimeError(
            "new benchmark mode requires PHYSIOLOAD_NEW_BENCHMARK_FOLDER"
        )
    if requested in {PHYSICAL_EXPERIMENT_FOLDER, PHYSICAL_BENCHMARK_FOLDER, PHYSICAL_DATA_VERSION}:
        raise ValueError("completed design folder names are reserved")
    return _validate_physical_name(requested)


def resolve_recorded_path(path: str | Path, env: Any) -> Path:
    """Resolve a recorded absolute Drive path without rewriting its provenance."""

    recorded = Path(path)
    if recorded.exists():
        return recorded
    parts = list(recorded.parts)
    try:
        project_index = parts.index("PhysioLoad_AI_Project")
    except ValueError:
        return recorded
    relative = parts[project_index + 1:]
    aliases = {
        LOGICAL_DATA_VERSION: PHYSICAL_DATA_VERSION,
        LOGICAL_EXPERIMENT_ID: PHYSICAL_EXPERIMENT_FOLDER,
        LOGICAL_BENCHMARK_ID: PHYSICAL_BENCHMARK_FOLDER,
    }
    relative = [aliases.get(part, part) for part in relative]
    return Path(env.artifacts_root).joinpath(*relative)


def _identity_payload(logical_id: str, physical_folder: str, kind: str) -> dict[str, str]:
    return {
        "kind": kind,
        "logical_id": logical_id,
        "physical_folder": physical_folder,
    }


def _claim_directory(path: Path, payload: dict[str, str], *, create: bool) -> Path:
    if not create and not path.is_dir():
        raise FileNotFoundError(f"saved experiment directory missing: {path}")
    identity_path = path / STORAGE_IDENTITY_FILENAME
    if identity_path.exists():
        stored = json.loads(identity_path.read_text(encoding="utf-8"))
        if stored != payload:
            raise RuntimeError(f"storage identity mismatch at {path}")
    elif path.exists() and any(path.iterdir()):
        # Existing scientific runs are governed by the root layout manifest and
        # their original manifests.  Never add or rewrite files in resume mode.
        if create:
            raise RuntimeError(f"unclaimed non-empty experiment directory: {path}")
    elif create:
        path.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return path


class ResolvedEnvironment:
    """Path-only adapter around an environment from any pinned code revision."""

    def __init__(self, base: Any):
        self._base = base

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    @property
    def storage_version(self) -> str:
        return physical_data_version(self.processed_version)

    @property
    def user_root(self) -> Path:
        return self.artifacts_root / "users" / self.user if self.per_user_dirs else self.artifacts_root

    @property
    def raw_dir(self) -> Path:
        root = self.raw_data_root or self.data_root
        return root / "data" / "raw"

    @property
    def version_root(self) -> Path:
        return self.data_root / "data"

    def _data_category(self, name: str) -> Path:
        return self.version_root / name / self.storage_version

    def _user_category(self, group: str, name: str) -> Path:
        return self.user_root / group / name / self.storage_version

    metadata_dir = property(lambda self: self._data_category("metadata"))
    interim_dir = property(lambda self: self._data_category("interim"))
    processed_dir = property(lambda self: self._data_category("processed"))
    splits_dir = property(lambda self: self._data_category("splits"))
    checkpoints_dir = property(lambda self: self._user_category("models", "checkpoints"))
    calibrators_dir = property(lambda self: self._user_category("models", "calibrators"))

    @property
    def outputs_dir(self) -> Path:
        return self.user_root / "outputs"

    predictions_dir = property(lambda self: self._user_category("outputs", "predictions"))
    metrics_dir = property(lambda self: self._user_category("outputs", "metrics"))
    figures_dir = property(lambda self: self._user_category("outputs", "figures"))
    reports_dir = property(lambda self: self._user_category("outputs", "reports"))
    logs_dir = property(lambda self: self._user_category("outputs", "logs"))

    @property
    def reference_review_dir(self) -> Path:
        return self.figures_dir / "reference_review" / "anatomical_lr_r3"

    def experiment_dir(
        self, category_dir: Path, logical_id: str, *, resume_current: bool
    ) -> Path:
        folder = physical_experiment_folder(logical_id, resume_current=resume_current)
        path = Path(category_dir) / folder
        payload = _identity_payload(logical_id, folder, "experiment")
        return _claim_directory(path, payload, create=not resume_current)

    def benchmark_dir(self, logical_id: str, *, resume_current: bool) -> Path:
        folder = physical_benchmark_folder(logical_id, resume_current=resume_current)
        path = self.outputs_dir / "extended_benchmark" / self.storage_version / folder
        payload = _identity_payload(logical_id, folder, "benchmark")
        return _claim_directory(path, payload, create=not resume_current)

    def with_user(self, user: str) -> "ResolvedEnvironment":
        updated = ResolvedEnvironment(replace(self._base, user=user))
        updated.ensure_directories()
        return updated

    def with_version(self, version: str) -> "ResolvedEnvironment":
        updated = ResolvedEnvironment(replace(self._base, processed_version=version))
        updated.ensure_directories()
        return updated

    def ensure_directories(self) -> None:
        # Create only stable infrastructure.  Run folders are claimed explicitly.
        directories = [
            self.metadata_dir,
            self.interim_dir,
            self.processed_dir,
            self.splits_dir,
            self.checkpoints_dir,
            self.calibrators_dir,
            self.predictions_dir,
            self.metrics_dir,
            self.figures_dir,
            self.reports_dir,
            self.logs_dir,
            self.reference_review_dir,
        ]
        # Raw dataset folders are runtime cache infrastructure, not Drive
        # placeholders.  Keep the historical local behavior for tests/local use.
        if self.raw_data_root is not None or not self.per_user_dirs:
            directories.extend(self.raw_dir / name for name in (
                "fit3d", "human36m", "mpi_inf_3dhp", "other"
            ))
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        return "\n".join([
            f"context       : {self.context}",
            f"user          : {self.user}",
            f"processed ver : {self.processed_version}",
            f"storage ver   : {self.storage_version}",
            f"device        : {self.device}",
            f"code root     : {self.root}",
            f"artifacts root: {self.artifacts_root}",
            f"data root     : {self.data_root}",
            f"metadata      : {self.metadata_dir}",
            f"interim       : {self.interim_dir}",
            f"processed     : {self.processed_dir}",
            f"splits        : {self.splits_dir}",
            f"checkpoints   : {self.checkpoints_dir}",
            f"calibrators   : {self.calibrators_dir}",
            f"metrics       : {self.metrics_dir}",
            f"predictions   : {self.predictions_dir}",
            f"figures       : {self.figures_dir}",
            f"reports       : {self.reports_dir}",
            f"logs          : {self.logs_dir}",
            f"review        : {self.reference_review_dir}",
            f"storage map   : {LOGICAL_EXPERIMENT_ID} -> {PHYSICAL_EXPERIMENT_FOLDER}",
        ])


def apply_storage_layout(env: Any) -> ResolvedEnvironment:
    return env if isinstance(env, ResolvedEnvironment) else ResolvedEnvironment(env)

