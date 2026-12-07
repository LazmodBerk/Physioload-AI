"""Eski v1 Drive yerleşimini güvenli biçimde ortak data/v1 düzenine taşır."""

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
    target = root / "data" / version
    pairs = [(root / "data" / category / version, target / category)
             for category in ("metadata", "interim", "processed", "splits")]
    user_root = root / "users" / user
    for category in ("checkpoints", "calibrators"):
        for source in (user_root / "models" / category / version, user_root / "models" / version / category, root / "models" / category / version):
            pairs.append((source, target / "models" / category))
    for category in ("predictions", "metrics", "figures", "reports", "logs", "reference_review"):
        destination = target / "reference_review" if category == "reference_review" else target / "outputs" / category
        for source in (user_root / "outputs" / category / version, user_root / "outputs" / version / category, root / "outputs" / category / version):
            pairs.append((source, destination))
    pairs.append((target / "outputs" / "reference_review", target / "reference_review"))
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
