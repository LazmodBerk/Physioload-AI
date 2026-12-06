"""FaceQR tarzı deterministik ve izlenebilir deney koşusu kayıtları."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from physioload_env import Environment


RUN_STATUSES = {"running", "completed", "interrupted", "failed"}
CONFIG_FILENAME = "config.json"
METRICS_FILENAME = "metrics.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not slug:
        raise ValueError("stage must contain at least one letter or number")
    return slug


def split_hash(splits_dir: Path) -> str:
    """Ayrım tanımlarının içerik ve göreli yol parmak izini hesaplar."""

    digest = hashlib.sha256()
    files = sorted(
        path for path in splits_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    ) if splits_dir.exists() else []
    for path in files:
        digest.update(path.relative_to(splits_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:12] if files else "(none)"


def set_seed(seed: int) -> int:
    """Python, NumPy ve varsa PyTorch tohumlarını birlikte sabitler."""

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def make_run_id(stage: str, *, identity: dict[str, Any]) -> str:
    """Aynı deney kimliğinden her zaman aynı klasör adını üretir."""

    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    token = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{_slug(stage)}_{token}"


@dataclass
class ExperimentRun:
    id: str
    env: "Environment"
    stage: str
    dirs: dict[str, Path]
    config: dict[str, Any]

    @property
    def config_path(self) -> Path:
        return self.dirs["checkpoints"] / CONFIG_FILENAME

    @property
    def metrics_path(self) -> Path:
        return self.dirs["metrics"] / METRICS_FILENAME

    @property
    def is_finished(self) -> bool:
        return self.config.get("status") == "completed"

    def save_config(self) -> None:
        self.config["updated_at"] = _utc_now()
        _atomic_json(self.config_path, self.config)

    def mark(self, status: str, *, error: str | None = None) -> None:
        if status not in RUN_STATUSES:
            raise ValueError(f"unsupported run status: {status}")
        self.config["status"] = status
        if error:
            self.config["error"] = error
        self.save_config()

    def record_metrics(
        self,
        metrics: dict[str, Any],
        *,
        split: str,
        synthetic_only: bool = False,
    ) -> Path:
        payload = {
            "run_id": self.id,
            "stage": self.stage,
            "split": split,
            "synthetic_only": bool(synthetic_only),
            "metrics": metrics,
            "provenance": {
                "data_version": self.config["data_version"],
                "model_version": self.config["model_version"],
                "thresholds": self.config["thresholds"],
                "seed": self.config["seed"],
                "split_hash": self.config["split_hash"],
                "git_commit": self.config["git_commit"],
            },
            "written_at": _utc_now(),
        }
        _atomic_json(self.metrics_path, payload)
        self.config["metrics_file"] = str(self.metrics_path.relative_to(self.env.artifacts_root))
        self.save_config()
        return self.metrics_path

    def __enter__(self) -> "ExperimentRun":
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is None:
            self.mark("completed")
        elif exc_type in (KeyboardInterrupt, SystemExit):
            self.mark("interrupted", error=str(exc))
        else:
            self.mark("failed", error=f"{exc_type.__name__}: {exc}")
        return False


def start_run(
    env: "Environment",
    stage: str,
    *,
    params: dict[str, Any],
    thresholds: dict[str, Any] | None = None,
    model_version: str,
    seed: int,
    notes: str = "",
) -> ExperimentRun:
    """Deney klasörlerini açar ve tekrar çalıştırmada aynı koşuyu bulur."""

    from physioload_env import require_git_commit

    identity = {
        "stage": stage,
        "params": params,
        "thresholds": thresholds or {},
        "model_version": model_version,
        "data_version": env.processed_version,
        "seed": int(seed),
    }
    run_id = make_run_id(stage, identity=identity)
    relative = Path(_slug(stage)) / env.processed_version / run_id
    dirs = {
        "checkpoints": env.checkpoints_dir / relative,
        "metrics": env.metrics_dir / relative,
        "predictions": env.predictions_dir / relative,
        "figures": env.figures_dir / relative,
        "reports": env.reports_dir / relative,
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    config_path = dirs["checkpoints"] / CONFIG_FILENAME
    existing = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if existing and existing.get("identity") != identity:
        raise RuntimeError(f"{run_id} exists with a different experiment identity")

    config = existing or {
        "run_id": run_id,
        "created_at": _utc_now(),
        "identity": identity,
    }
    config.update({
        "user": env.user,
        "stage": stage,
        "status": "completed" if existing.get("status") == "completed" else "running",
        "data_version": env.processed_version,
        "model_version": model_version,
        "params": params,
        "thresholds": thresholds or {},
        "seed": int(seed),
        "split_hash": split_hash(env.splits_dir),
        "git_commit": require_git_commit(env.root),
        "device": str(env.device),
        "context": env.context,
        "notes": notes,
        "paths": {
            name: str(path.relative_to(env.artifacts_root)) for name, path in dirs.items()
        },
    })
    run = ExperimentRun(run_id, env, stage, dirs, config)
    run.save_config()
    set_seed(seed)
    return run


def list_runs(env: "Environment", *, stage: str | None = None) -> list[ExperimentRun]:
    """Kullanıcının kayıtlı koşularını config dosyalarından listeler."""

    base = env.checkpoints_dir / _slug(stage) if stage else env.checkpoints_dir
    runs: list[ExperimentRun] = []
    if not base.exists():
        return runs
    for config_path in sorted(base.rglob(CONFIG_FILENAME)):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run_stage = config["stage"]
        run_id = config["run_id"]
        relative = Path(_slug(run_stage)) / config["data_version"] / run_id
        dirs = {
            "checkpoints": env.checkpoints_dir / relative,
            "metrics": env.metrics_dir / relative,
            "predictions": env.predictions_dir / relative,
            "figures": env.figures_dir / relative,
            "reports": env.reports_dir / relative,
        }
        runs.append(ExperimentRun(run_id, env, run_stage, dirs, config))
    return runs
