"""Experiment logging: Weights & Biases when available, a local JSONL file always.

The JSONL copy means metrics survive even if W&B is offline or not installed, and the results
table in ``eval/report.py`` can be rebuilt from files alone.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Tracker:
    def __init__(self, run_dir: str | Path, cfg: dict, project: str = "galaxy-atlas"):
        self.path = Path(run_dir) / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wandb = None
        if os.environ.get("WANDB_API_KEY") and os.environ.get("WANDB_MODE") != "disabled":
            try:
                import wandb

                # resume="allow" with a fixed id keeps one W&B run across many sessions.
                self._wandb = wandb.init(
                    project=project, name=cfg["name"], id=cfg["name"], resume="allow", config=cfg
                )
            except Exception as exc:
                print(f"[track] W&B unavailable, logging locally only: {exc}")

    def __call__(self, metrics: dict[str, float], step: int) -> None:
        record = {"step": step, "time": time.time(), **metrics}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)
        else:
            print(f"step {step}: " + ", ".join(f"{k}={v:.4g}" for k, v in metrics.items()))

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
