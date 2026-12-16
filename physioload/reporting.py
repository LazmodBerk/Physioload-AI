"""Auditable experiment reports for measurement-level decisions."""

from __future__ import annotations

import html
import json
from pathlib import Path


REQUIRED_PROVENANCE = ("data_version", "model_version", "thresholds", "seed", "git_commit")


def validate_provenance(provenance: dict) -> None:
    missing = [key for key in REQUIRED_PROVENANCE if key not in provenance]
    if missing:
        raise ValueError(f"missing report provenance: {missing}")
    empty = [
        key for key in ("data_version", "model_version", "git_commit")
        if not str(provenance[key]).strip() or provenance[key] == "(unknown)"
    ]
    if empty:
        raise ValueError(f"empty report provenance: {empty}")
    if not isinstance(provenance["thresholds"], dict):
        raise ValueError("report thresholds provenance must be a dictionary")
    if not isinstance(provenance["seed"], int):
        raise ValueError("report seed provenance must be an integer")


def write_html_report(
    path: str | Path,
    *,
    title: str,
    summaries: dict[str, dict],
    provenance: dict,
    limitations: list[str],
) -> Path:
    """Write a dependency-free HTML report and machine-readable JSON sidecar."""

    validate_provenance(provenance)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for summary in summaries.values() for key in summary})
    rows = []
    for name, summary in summaries.items():
        cells = "".join(f"<td>{html.escape(str(summary.get(column, '')))}</td>" for column in columns)
        rows.append(f"<tr><th>{html.escape(name)}</th>{cells}</tr>")
    provenance_rows = "".join(
        f"<dt>{html.escape(str(key))}</dt><dd><code>{html.escape(json.dumps(value, ensure_ascii=False))}</code></dd>"
        for key, value in provenance.items()
    )
    limitation_rows = "".join(f"<li>{html.escape(item)}</li>" for item in limitations)
    document = f"""<!doctype html>
<html lang=\"tr\"><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd1d1;padding:.55rem;text-align:left}}
thead{{background:#eaf2f8}}code{{overflow-wrap:anywhere}}dt{{font-weight:700;margin-top:.6rem}}</style></head>
<body><h1>{html.escape(title)}</h1><p>Bu rapor fiziksel hesaplanabilirlik ile güvenilirliği ayrı değerlendirir.</p>
<h2>A0–A4 sonuçları</h2><table><thead><tr><th>Aşama</th>{''.join(f'<th>{html.escape(c)}</th>' for c in columns)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table><h2>Deney köken bilgisi</h2><dl>{provenance_rows}</dl>
<h2>Sınırlılıklar</h2><ul>{limitation_rows}</ul></body></html>"""
    destination.write_text(document, encoding="utf-8")
    sidecar = destination.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "title": title, "summaries": summaries, "provenance": provenance,
        "limitations": limitations,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination
