"""Run directories: every run records the configuration it used next to its results."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


def open_run(root: str | Path, label: str, config: dict) -> Path:
    """Create ``root/<timestamp>-<label>/`` holding the configuration and where the code stood."""
    started = datetime.now()
    meta = {
        "label": label,
        "started": started.isoformat(timespec="seconds"),
        "git": git_state(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    path = Path(root) / f"{started:%Y%m%d-%H%M%S}-{label}"
    path.mkdir(parents=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def git_state() -> dict:
    """The commit the code is at, and whether anything outside ``runs/`` differs from it."""

    def git(*args: str) -> str | None:
        done = subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain", "--", ":(top)", ":(top,exclude)runs")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}
