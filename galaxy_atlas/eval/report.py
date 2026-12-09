"""Turn the per-encoder result JSONs into one results table (Markdown and CSV)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

COLUMNS = [
    ("galaxy10", "knn_top1_k20", "kNN@20"),
    ("galaxy10", "probe_top1", "probe top-1"),
    ("galaxy10", "map_at_12", "mAP@12"),
    ("gz_decals", "r2_mean@0.01", "votes R² (1%)"),
    ("gz_decals", "r2_mean@0.1", "votes R² (10%)"),
    ("gz_decals", "r2_mean@1", "votes R² (100%)"),
]
# Shown, but marked: these saw Galaxy Zoo labels during their own training.
REFERENCE_ONLY = {"zoobot_convnext_nano"}


def collect(results_dir: str | Path) -> dict[str, dict[str, dict]]:
    table: dict[str, dict[str, dict]] = {}
    for path in sorted(Path(results_dir).glob("*__*.json")):
        r = json.loads(path.read_text())
        table.setdefault(r["encoder"], {})[r["dataset"]] = r
    return table


def _cell(r: dict | None, key: str) -> str:
    if not r or key not in r:
        return "–"
    std = r.get(f"{key}_std")
    return f"{r[key]:.3f} ± {std:.3f}" if std else f"{r[key]:.3f}"


def write(results_dir: str | Path, out_md: str | Path, out_csv: str | Path | None = None) -> str:
    table = collect(results_dir)
    header = "| encoder | " + " | ".join(c[2] for c in COLUMNS) + " |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 1)]
    rows_csv = []
    for enc in sorted(table, key=lambda e: (e in REFERENCE_ONLY, e)):
        label = f"{enc} †" if enc in REFERENCE_ONLY else enc
        cells = [_cell(table[enc].get(ds), key) for ds, key, _ in COLUMNS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        rows_csv.append([enc, *cells])
    lines.append("")
    lines.append(
        "† trained with Galaxy Zoo labels: an upper-bound reference, not a like-for-like result."
    )
    md = "\n".join(lines) + "\n"
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(md, encoding="utf-8")
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["encoder", *(c[2] for c in COLUMNS)], *rows_csv])
    return md
