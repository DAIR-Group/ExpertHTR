"""Optional Weights & Biases logging (numbers and hyper-parameters only).

The project never reads or stores an API key: run `wandb login` yourself. Page text,
images, code, git metadata, console output and local paths are not uploaded.
"""

from __future__ import annotations

import numbers
import os
from typing import Any, Dict, Optional

from .runtime import get_logger

_PUBLIC_SECTIONS = ("pfmoe", "cells", "pointer", "evidence", "loss", "train", "eval")


def _flatten(row: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    flat: Dict[str, float] = {}
    for key, value in row.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}/"))
        elif isinstance(value, numbers.Number):
            flat[f"{prefix}{key}"] = float(value)
    return flat


class Tracker:
    def __init__(self, run: Optional[Any] = None):
        self.run = run

    def log(self, row: Dict[str, Any], step: int, prefix: str = "") -> None:
        if self.run is not None:
            self.run.log(_flatten(row, prefix), step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None


def start_tracking(cfg: Dict[str, Any]) -> Tracker:
    options = cfg["wandb"]
    if not options["enabled"]:
        return Tracker()
    for name, value in (("WANDB_DISABLE_CODE", "true"), ("WANDB_DISABLE_GIT", "true"), ("WANDB_CONSOLE", "off")):
        os.environ[name] = value
    try:
        import wandb

        run = wandb.init(
            project=options["project"], entity=options["entity"], name=cfg["run"]["name"], mode=options["mode"],
            config={name: cfg[name] for name in _PUBLIC_SECTIONS},
            settings=wandb.Settings(x_disable_meta=True, x_disable_stats=True, save_code=False),
        )
    except Exception as error:      # logging must never stop a training run
        get_logger().warning("W&B logging disabled: %s", error)
        return Tracker()
    return Tracker(run)
