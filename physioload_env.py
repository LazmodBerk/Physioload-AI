"""Yerel, VS Code Colab ve tarayıcı Colab ortamları için ortak kurulum.

FaceQR ile aynı depolama sözleşmesi kullanılır: kod çalışma diskinde,
paylaşılan veri ve kişiye özel deney artefaktları Drive'da tutulur.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


DEFAULT_DRIVE_PROJECT = "MyDrive/PhysioLoad_AI_Project"
# Shared data and personal artifacts use category-first version folders.
DEFAULT_VERSION = "v1"
DRIVE_MOUNT_POINT = "/content/drive"
MANIFEST_FILENAME = "manifest.json"
RESERVED_DATA_DIRS = {"archives", "raw", "metadata", "interim", "processed", "splits", "local-runtime"}
KNOWN_USERS = {
    "berk-can": {"berk can", "berk can sefer", "berkcan", "brcnsfr6104@gmail.com"},
}


def validate_processed_version(version: str) -> str:
    if not version or version in {".", ".."} or any(c in version for c in "/\\") or version.lower() in RESERVED_DATA_DIRS:
        raise ValueError("processed version must be a simple non-reserved directory name")
    return version


def in_colab() -> bool:
    return "google.colab" in sys.modules


def in_vscode() -> bool:
    return bool(os.environ.get("VSCODE_PID") or os.environ.get("TERM_PROGRAM") == "vscode")


def default_num_workers() -> int:
    return 0 if platform.system() in {"Windows", "Darwin"} else min(4, os.cpu_count() or 1)


def get_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def mount_drive(mount_point: str = DRIVE_MOUNT_POINT) -> Path | None:
    """Drive'ı Colab'da bağlar; kalıcı depolama yoksa çalışmayı durdurur."""

    if not in_colab():
        return None
    if os.path.ismount(mount_point):
        return Path(mount_point)
    try:
        from google.colab import drive

        drive.mount(mount_point)
    except Exception as error:  # pragma: no cover - only available in Colab
        raise RuntimeError(
            "Google Drive bağlanamadı; veri ve deney sonuçları geçici runtime "
            "diskine yazılmayacak"
        ) from error
    if not os.path.ismount(mount_point):
        raise RuntimeError(f"Google Drive bağlama noktası doğrulanamadı: {mount_point}")
    return Path(mount_point)


def find_local_root(start: Path | None = None) -> Path:
    candidate = (start or Path.cwd()).resolve()
    for path in (candidate, *candidate.parents):
        if (path / "physioload_env.py").exists() and (path / "physioload").is_dir():
            return path
    raise FileNotFoundError("physioload_env.py was not found above the current directory")


def _normalize_user(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower().replace("_", "-")
    for folder, aliases in KNOWN_USERS.items():
        accepted = {folder, *(alias.lower() for alias in aliases)}
        if normalized in accepted or value.strip().lower() in accepted:
            return folder
    return None


def _git_identity(root: Path) -> str | None:
    for key in ("user.email", "user.name"):
        try:
            value = subprocess.check_output(
                ["git", "-C", str(root), "config", key], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            continue
        resolved = _normalize_user(value)
        if resolved:
            return resolved
    return None


def resolve_user(user: str | None, root: Path, *, allow_unknown: bool = False) -> str:
    explicit = user or os.environ.get("PHYSIOLOAD_USER")
    if explicit:
        resolved = _normalize_user(explicit)
        if resolved:
            return resolved
        if allow_unknown:
            return explicit.strip().lower().replace(" ", "-")
        raise ValueError(f"unknown user {explicit!r}; known users: {', '.join(KNOWN_USERS)}")
    identity_file = root / ".physioload_user"
    if not in_colab() and identity_file.exists():
        resolved = _normalize_user(identity_file.read_text(encoding="utf-8"))
        if resolved:
            return resolved
    return _git_identity(root) or "berk-can"


def fingerprint(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def git_commit(root: Path | None = None) -> str:
    """Geçerli kaynak commit'ini deney kaydı için döndürür."""

    explicit = os.environ.get("PHYSIOLOAD_GIT_COMMIT", "").strip()
    if explicit:
        return explicit

    command = ["git"]
    if root is not None:
        command.extend(["-C", str(root)])
    command.extend(["rev-parse", "--short", "HEAD"])
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError:
        return "(unknown)"
    return result.stdout.strip() or "(unknown)"


def require_git_commit(root: Path | None = None) -> str:
    """Kaynak revizyonunu döndürür; paket kopyasında açık kimlik ister."""

    revision = git_commit(root)
    if revision == "(unknown)":
        raise RuntimeError(
            "Git commit kaydı gerekli; Git checkout kullanın veya "
            "PHYSIOLOAD_GIT_COMMIT ayarlayın"
        )
    return revision


def read_manifest(directory: Path) -> dict[str, Any] | None:
    path = directory / MANIFEST_FILENAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_manifest(directory: Path, params: dict[str, Any]) -> tuple[str, str]:
    path = directory / MANIFEST_FILENAME
    if not path.exists():
        if directory.exists() and any(directory.iterdir()):
            return "unmanaged", f"data exists but {MANIFEST_FILENAME} is missing"
        return "new", "directory is empty and ready to write"
    manifest = read_manifest(directory) or {}
    expected = fingerprint(params)
    if manifest.get("fingerprint") == expected:
        return "match", f"manifest matches {expected}"
    stored = manifest.get("params", {})
    differences = [
        f"  {key}: {stored.get(key)!r} -> {params.get(key)!r}"
        for key in sorted(set(stored) | set(params))
        if stored.get(key) != params.get(key)
    ]
    return (
        "mismatch",
        "parameters differ:\n" + "\n".join(differences)
        + "\nuse a new experiment identity under v1 instead of overwriting it",
    )


def write_manifest(
    directory: Path,
    params: dict[str, Any],
    *,
    version: str,
    counts: dict | None = None,
    user: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    status, message = check_manifest(directory, params)
    if status in {"mismatch", "unmanaged"}:
        raise ValueError(message)
    if status == "match":
        return read_manifest(directory) or {}
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": version,
        "fingerprint": fingerprint(params),
        "params": params,
        "counts": counts or {},
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "created_by": user or "(unknown)",
        "git_commit": require_git_commit(root),
    }
    path = directory / "manifest.json"
    if not path.exists():
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


@dataclass(frozen=True)
class Environment:
    root: Path
    artifacts_root: Path
    data_root: Path
    user: str
    processed_version: str
    device: str
    context: str
    per_user_dirs: bool = False
    raw_data_root: Path | None = None

    @property
    def user_root(self) -> Path:
        return self.artifacts_root / "users" / self.user if self.per_user_dirs else self.artifacts_root

    @property
    def raw_dir(self) -> Path:
        root = self.raw_data_root or self.data_root
        return root / "data" / "raw"

    @property
    def version_root(self) -> Path:
        """Shared data root. Each category has its own version directory."""
        return self.data_root / "data"

    @property
    def metadata_dir(self) -> Path:
        return self.version_root / "metadata" / self.processed_version

    @property
    def interim_dir(self) -> Path:
        return self.version_root / "interim" / self.processed_version

    @property
    def processed_dir(self) -> Path:
        return self.version_root / "processed" / self.processed_version

    @property
    def splits_dir(self) -> Path:
        return self.version_root / "splits" / self.processed_version

    @property
    def checkpoints_dir(self) -> Path:
        return self.user_root / "models" / "checkpoints" / self.processed_version

    @property
    def calibrators_dir(self) -> Path:
        return self.user_root / "models" / "calibrators" / self.processed_version

    @property
    def outputs_dir(self) -> Path:
        return self.user_root / "outputs"

    @property
    def predictions_dir(self) -> Path:
        return self.outputs_dir / "predictions" / self.processed_version

    @property
    def metrics_dir(self) -> Path:
        return self.outputs_dir / "metrics" / self.processed_version

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures" / self.processed_version

    @property
    def reports_dir(self) -> Path:
        return self.outputs_dir / "reports" / self.processed_version

    @property
    def logs_dir(self) -> Path:
        return self.outputs_dir / "logs" / self.processed_version

    @property
    def reference_review_dir(self) -> Path:
        return self.figures_dir / "reference_review" / "anatomical_lr_r3"

    def with_user(self, user: str) -> "Environment":
        updated = replace(self, user=resolve_user(user, self.root))
        updated.ensure_directories()
        return updated

    def with_version(self, version: str) -> "Environment":
        validate_processed_version(version)
        updated = replace(self, processed_version=version)
        updated.ensure_directories()
        return updated

    def ensure_directories(self) -> None:
        for directory in (
            self.raw_dir / "fit3d",
            self.raw_dir / "human36m",
            self.raw_dir / "mpi_inf_3dhp",
            self.raw_dir / "other",
            self.metadata_dir,
            self.interim_dir / "static_frames",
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
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        return "\n".join(
            [
                f"context       : {self.context}",
                f"user          : {self.user}",
                f"processed ver : {self.processed_version}",
                f"device        : {self.device}",
                f"code root     : {self.root}",
                f"artifacts root: {self.artifacts_root}",
                f"data root     : {self.data_root}",
                f"data layout  : {self.version_root}",
                f"data version : {self.processed_version}",
                f"raw data root : {self.raw_data_root or self.data_root}",
                f"user root     : {self.user_root}",
                f"models root   : {self.user_root / 'models'}",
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
                f"outputs root  : {self.outputs_dir}",
            ]
        )


def setup_environment(
    *,
    root: str | Path | None = None,
    artifacts_root: str | Path | None = None,
    data_root: str | Path | None = None,
    raw_data_root: str | Path | None = None,
    user: str | None = None,
    processed_version: str | None = None,
    drive_project: str = DEFAULT_DRIVE_PROJECT,
    per_user_dirs: bool | None = None,
    create_dirs: bool = True,
) -> Environment:
    project_root = Path(root).expanduser().resolve() if root else find_local_root()
    drive_root: Path | None = None
    if in_colab() and artifacts_root is None:
        mount_point = mount_drive()
        if mount_point is not None:
            drive_root = (mount_point / drive_project).expanduser().resolve()
            if not drive_root.exists():
                raise FileNotFoundError(
                    f"{drive_root} bulunamadı; paylaşılan proje klasörünü MyDrive'a "
                    "kısayol olarak ekleyin"
                )

    configured_artifacts = artifacts_root or os.environ.get("PHYSIOLOAD_ARTIFACTS_ROOT")
    if configured_artifacts:
        artifact_path = Path(configured_artifacts).expanduser().resolve()
    else:
        artifact_path = drive_root or project_root
    configured_data = data_root or os.environ.get("PHYSIOLOAD_DATA_ROOT")
    data_path = Path(configured_data).expanduser().resolve() if configured_data else artifact_path
    configured_raw = raw_data_root or os.environ.get("PHYSIOLOAD_RAW_DATA_ROOT")
    raw_path = Path(configured_raw).expanduser().resolve() if configured_raw else None
    version = processed_version or os.environ.get("PHYSIOLOAD_PROCESSED_VERSION", DEFAULT_VERSION)
    validate_processed_version(version)
    if per_user_dirs is None:
        per_user_dirs = artifact_path != project_root
    context = "colab (vscode)" if in_colab() and in_vscode() else "colab" if in_colab() else "vscode local" if in_vscode() else "local"
    env = Environment(
        root=project_root,
        artifacts_root=artifact_path,
        data_root=data_path,
        user=resolve_user(user, project_root),
        processed_version=version,
        device=get_device(),
        context=context,
        per_user_dirs=bool(per_user_dirs),
        raw_data_root=raw_path,
    )
    from physioload_storage import apply_storage_layout

    resolved = apply_storage_layout(env)
    if create_dirs:
        resolved.ensure_directories()
    return resolved


def user_selector(env: Environment):
    try:
        import ipywidgets as widgets
    except ImportError:
        return env.user
    options = [(name, name) for name in KNOWN_USERS]
    return widgets.Dropdown(options=options, value=env.user, description="user:")


def selected_user(selector, env: Environment) -> str:
    value = getattr(selector, "value", selector) or env.user
    return resolve_user(str(value), env.root)


def version_selector(env: Environment):
    versions_root = env.version_root / "processed"
    versions = sorted(path.name for path in versions_root.iterdir()
                      if path.is_dir() and path.name.lower() not in RESERVED_DATA_DIRS)
    if env.processed_version not in versions:
        versions.append(env.processed_version)
    try:
        import ipywidgets as widgets
    except ImportError:
        return env.processed_version
    return widgets.Dropdown(options=versions, value=env.processed_version, description="version:")


def selected_version(selector, env: Environment) -> str:
    return str(getattr(selector, "value", selector) or env.processed_version)


def flush_drive() -> None:
    """Açık Drive bağlantısını ayırmadan dosya sistemi tamponlarını yazar."""

    sync = getattr(os, "sync", None)
    if sync is not None:
        sync()

