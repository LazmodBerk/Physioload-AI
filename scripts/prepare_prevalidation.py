#!/usr/bin/env python3
"""Mevcut 02 çıktılarını yeniden taramadan 150 karelik ön doğrulama seçimi hazırlar."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physioload.prevalidation import prepare_prevalidation
from physioload_env import setup_environment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-map", default=os.environ.get("PHYSIOLOAD_CAMERA_VIEW_MAP", ""))
    parser.add_argument("--pose-map", default=os.environ.get("PHYSIOLOAD_POSE_LABEL_MAP", ""))
    parser.add_argument("--target", type=int, default=int(os.environ.get("PHYSIOLOAD_PREVALIDATION_TARGET", "150")))
    parser.add_argument('--reserve', type=int, default=int(os.environ.get('PHYSIOLOAD_PREVALIDATION_RESERVE','50')))
    args = parser.parse_args()
    env = setup_environment(root=ROOT)
    result = prepare_prevalidation(env, camera_map_path=args.camera_map, pose_map_path=args.pose_map, target=args.target, reserve=args.reserve)
    print(result.coverage.to_string(index=False))
    print(f"Seçim: {result.selection_path}")
    if not bool(result.coverage.iloc[0].target_met):
        print(f"Kanıt eksiği raporu: {env.metrics_dir / 'prevalidation_missing_evidence.csv'}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
