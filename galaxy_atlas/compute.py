"""The compute ledger: how many GPU-hours the planned runs need, against the free quotas.

Every runnable config carries a block like::

    compute: {platform: kaggle, gpu_hours: 20, status: planned}

Files whose name starts with ``_`` are shared bases, not runs, and are skipped.
"""

from __future__ import annotations

from pathlib import Path

from .config import load_config

KAGGLE_GPU_HOURS_PER_WEEK = 30.0


def collect(config_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(config_dir).rglob("*.yaml")):
        if path.name.startswith("_"):
            continue
        cfg = load_config(path)
        comp = cfg.get("compute") or {}
        if "gpu_hours" not in comp:
            continue
        rows.append(
            {
                "run": cfg["name"],
                "file": str(path.relative_to(config_dir)),
                "platform": comp.get("platform", "kaggle"),
                "gpu_hours": float(comp["gpu_hours"]),
                "status": comp.get("status", "planned"),
                "tier": comp.get("tier", "core"),
            }
        )
    return rows


def report(config_dir: str | Path) -> str:
    rows = collect(config_dir)
    if not rows:
        return "no runs with a compute block found"
    w = max(len(r["run"]) for r in rows)
    lines = [f"{'run':<{w}}  {'platform':<8} {'tier':<7} {'status':<9} {'GPU-h':>6}"]
    lines.append("-" * len(lines[0]))
    for r in rows:
        run, plat, tier, status = r["run"], r["platform"], r["tier"], r["status"]
        lines.append(f"{run:<{w}}  {plat:<8} {tier:<7} {status:<9} {r['gpu_hours']:>6.1f}")
    total = sum(r["gpu_hours"] for r in rows)
    remaining = sum(r["gpu_hours"] for r in rows if r["status"] != "done")
    core = sum(r["gpu_hours"] for r in rows if r["tier"] == "core" and r["status"] != "done")
    lines.append("-" * len(lines[0]))
    lines.append(f"total {total:.1f} GPU-h; remaining {remaining:.1f} (core only {core:.1f})")
    lines.append(
        f"~ {remaining / KAGGLE_GPU_HOURS_PER_WEEK:.1f} weeks of the Kaggle quota "
        f"({KAGGLE_GPU_HOURS_PER_WEEK:.0f} GPU-h/week), less with Colab overflow"
    )
    return "\n".join(lines)
