"""Eski v1 Drive yerleşimini güvenli biçimde kategori/v1 ve kullanıcıya özel sonuç düzenine taşır."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil


@dataclass(frozen=True)
class MigrationRecord:
    source: Path
    destination: Path
    status: str


def migration_pairs(root: Path, user: str = "berk-can", version: str = "v1") -> list[tuple[Path, Path]]:
    from physioload_env import validate_processed_version
    validate_processed_version(version)
    if not user or user in {".", ".."} or "/" in user or "\\" in user:
        raise ValueError("user must be a simple directory name")
    legacy = root / "data" / version
    user_root = root / "users" / user
    pairs = [(legacy / category, root / "data" / category / version)
             for category in ("metadata", "interim", "processed", "splits")]
    for category in ("checkpoints", "calibrators"):
        destination = user_root / "models" / category / version
        for source in (legacy / "models" / category,
                       user_root / "models" / version / category,
                       root / "models" / category / version):
            pairs.append((source, destination))
    for category in ("predictions", "metrics", "figures", "reports", "logs"):
        destination = user_root / "outputs" / category / version
        for source in (legacy / "outputs" / category,
                       user_root / "outputs" / version / category,
                       root / "outputs" / category / version):
            pairs.append((source, destination))
    review = user_root / "outputs" / "figures" / version / "reference_review"
    for source in (legacy / "reference_review", legacy / "outputs" / "reference_review",
                   user_root / "outputs" / "reference_review" / version,
                   user_root / "outputs" / version / "reference_review",
                   root / "outputs" / "reference_review" / version):
        pairs.append((source, review))
    pairs.append((legacy / "history", root / "data" / "interim" / version / "_history"))
    # Older pose checkpoints lived beside shared interim data. Copy them to
    # the user-specific checkpoint category while retaining their run ID.
    for interim in (legacy / "interim", root / "data" / "interim" / version):
        if interim.is_dir():
            for run in sorted(interim.iterdir()):
                if run.is_dir() and (run / "pose_checkpoint").is_dir():
                    pairs.append((run / "pose_checkpoint",
                                  user_root / "models" / "checkpoints" / version / run.name / "pose_checkpoint"))
    return pairs


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def migrate_layout(root: str | Path, *, user: str = "berk-can", version: str = "v1", apply: bool = False) -> list[MigrationRecord]:
    """Dosyaları kopyalar; kaynakları silmez ve farklı hedeflerin üzerine yazmaz."""

    base = Path(root).expanduser().resolve()
    records: list[MigrationRecord] = []
    for source_dir, destination_dir in migration_pairs(base, user, version):
        if not source_dir.exists():
            continue
        for source in sorted(path for path in source_dir.rglob("*") if path.is_file()):
            destination = destination_dir / source.relative_to(source_dir)
            if destination.exists():
                status = "already_identical" if source.stat().st_size == destination.stat().st_size and _digest(source) == _digest(destination) else "conflict"
            else:
                status = "would_copy" if not apply else "copied"
                if apply:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
            records.append(MigrationRecord(source, destination, status))
    return records
