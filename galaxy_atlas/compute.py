"""The compute ledger: GPU-hours per run and per week, against the free quotas.

Every runnable config carries a block like::

    compute: {platform: kaggle, gpu_hours: 15, tier: core, week: {1: 7.5, 2: 7.5}}

- ``tier``: ``core`` (the project needs it), ``stretch`` or ``optional`` (cut first);
- ``week``: when it runs in the GPU schedule — an int, a ``{week: hours}`` split for runs that
  span weeks, or absent for unscheduled. The ledger checks every week's Kaggle total against
  the 30 GPU-hour weekly quota, so the schedule in docs/PLAN.md cannot silently drift.

Files whose name starts with ``_`` are shared bases, not runs, and are skipped.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .config import load_config

KAGGLE_GPU_HOURS_PER_WEEK = 30.0
TIERS = ("core", "stretch", "optional")


def _weeks(comp: dict, hours: float) -> dict[int, float]:
    week = comp.get("week")
    if week is None:
        return {}
    if isinstance(week, int):
        return {week: hours}
    split = {int(k): float(v) for k, v in week.items()}
    if abs(sum(split.values()) - hours) > 1e-6:
        raise ValueError(f"week split {split} does not add up to gpu_hours={hours}")
    return split


def collect(config_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(config_dir).rglob("*.yaml")):
        if path.name.startswith("_"):
            continue
        cfg = load_config(path)
        comp = cfg.get("compute") or {}
        if "gpu_hours" not in comp:
            continue
        tier = comp.get("tier", "core")
        if tier not in TIERS:
            raise ValueError(f"{path}: tier must be one of {TIERS}, got {tier!r}")
        hours = float(comp["gpu_hours"])
        rows.append(
            {
                "run": cfg["name"],
                "file": str(path.relative_to(config_dir)),
                "platform": comp.get("platform", "kaggle"),
                "gpu_hours": hours,
                "status": comp.get("status", "planned"),
                "tier": tier,
                "seeds": len(cfg.get("seeds") or [cfg.get("seed", 0)]),
                "weeks": _weeks(comp, hours),
            }
        )
    return rows


def weekly(rows: list[dict]) -> dict[int, dict[str, float]]:
    """``{week: {platform: hours}}`` over scheduled, unfinished runs."""
    out: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r["status"] == "done":
            continue
        for w, h in r["weeks"].items():
            out[w][r["platform"]] += h
    return {w: dict(p) for w, p in sorted(out.items())}


def over_quota(rows: list[dict]) -> list[int]:
    return [
        w for w, p in weekly(rows).items() if p.get("kaggle", 0) > KAGGLE_GPU_HOURS_PER_WEEK + 1e-9
    ]


def _when(weeks: dict[int, float]) -> str:
    if not weeks:
        return "-"
    return "+".join(f"w{w}" for w in sorted(weeks))


def report(config_dir: str | Path) -> str:
    rows = collect(config_dir)
    if not rows:
        return "no runs with a compute block found"
    rows.sort(key=lambda r: (min(r["weeks"], default=99), TIERS.index(r["tier"]), r["run"]))
    w = max(len(r["run"]) for r in rows)
    head = f"{'run':<{w}}  {'platform':<8} {'tier':<8} {'seeds':>5} {'when':<6} {'GPU-h':>6}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['run']:<{w}}  {r['platform']:<8} {r['tier']:<8} {r['seeds']:>5} "
            f"{_when(r['weeks']):<6} {r['gpu_hours']:>6.1f}"
        )
    lines.append("-" * len(head))

    todo = [r for r in rows if r["status"] != "done"]
    by_tier = {t: sum(r["gpu_hours"] for r in todo if r["tier"] == t) for t in TIERS}
    lines.append(
        f"remaining {sum(by_tier.values()):.1f} GPU-h: "
        + ", ".join(f"{t} {h:.1f}" for t, h in by_tier.items())
    )
    lines.append("")
    lines.append(f"week  kaggle (quota {KAGGLE_GPU_HOURS_PER_WEEK:.0f})  colab")
    for wk, plat in weekly(rows).items():
        k = plat.get("kaggle", 0.0)
        flag = "  OVER QUOTA" if k > KAGGLE_GPU_HOURS_PER_WEEK + 1e-9 else ""
        lines.append(f"{wk:>4}  {k:>6.1f}              {plat.get('colab', 0.0):>5.1f}{flag}")
    unscheduled = sum(r["gpu_hours"] for r in todo if not r["weeks"])
    if unscheduled:
        lines.append(f"unscheduled: {unscheduled:.1f} GPU-h")
    return "\n".join(lines)
