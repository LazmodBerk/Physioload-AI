#!/usr/bin/env python3
"""Eski Drive çıktılarını silmeden güncel v1 yerleşimine kopyalar."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physioload.layout_migration import migrate_layout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="PhysioLoad_AI_Project klasörü")
    parser.add_argument("--user", default="berk-can")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--apply", action="store_true", help="Varsayılan kuru çalıştırma yerine güvenli kopyalamayı yap")
    args = parser.parse_args()
    records = migrate_layout(args.root, user=args.user, version=args.version, apply=args.apply)
    for record in records:
        print(f"{record.status:18} {record.source} -> {record.destination}")
    conflicts = sum(record.status == "conflict" for record in records)
    print(f"Toplam {len(records)} dosya; çakışma: {conflicts}; kaynaklar silinmedi.")
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
