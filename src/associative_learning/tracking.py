"""Experiment tracking (wandb) + git-tracked result files.

Two deliberately separate mechanisms:

1. **run tracking** (wandb) — watch a job live, compare hyperparameters.
   Opt-in: no API key or WANDB_MODE=disabled makes this a silent no-op, so
   training never depends on it.

2. **result records** (`results/*.json`) — the durable artifact behind the
   paper's comparison tables. Plain JSON, git-tracked, regenerable, and
   readable without an account or network. wandb is a convenience on top of
   this, never a replacement: if the only copy of a result lives in a
   dashboard, nobody can verify it later.

Metric names are fixed here (see METRIC_* constants) so all five team members
log comparable fields. Inconsistent naming is the usual failure mode with a
shared dashboard.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

# --- canonical metric names -------------------------------------------------
# Use these everywhere. Adding a name is fine; renaming one breaks comparability.
METRIC_LOSS = "loss"
METRIC_ACC = "accuracy"
METRIC_ITERS_FREE = "iters_free"          # iterations to converge, free phase
METRIC_ITERS_NUDGED = "iters_nudged"      # iterations to converge, nudged phase
METRIC_DIVERGED = "diverged_frac"         # fraction hitting the iteration cap
METRIC_ENERGY_FREE = "energy_free"
METRIC_ENERGY_NUDGED = "energy_nudged"
METRIC_GRAD_SIGNAL = "grad_signal"        # ||s_free - s_nudged||
METRIC_BETA = "beta"                      # nudging factor
METRIC_STEP = "step"


def _wandb_available() -> bool:
    try:
        import wandb  # noqa: F401
    except ImportError:
        return False
    return True


def _enabled() -> bool:
    """Tracking is opt-in. Disabled when explicitly off, or no credentials."""
    if config.WANDB_MODE.lower() in ("disabled", "off", "false", "0"):
        return False
    if config.WANDB_MODE.lower() == "offline":
        return _wandb_available()
    if not config.WANDB_API_KEY:
        return False
    return _wandb_available()


class Tracker:
    """No-op unless wandb is configured. Safe to call unconditionally.

    `group` is one experiment/sweep; `tags` label the person and workstream.
    Both are per-experiment, so they are passed here rather than read from .env.
    """

    def __init__(
        self,
        name: str | None = None,
        config_dict: dict | None = None,
        group: str | None = None,
        tags: list[str] | None = None,
    ):
        self.run = None
        self._enabled = _enabled()
        self._run_name = name
        if not self._enabled:
            return
        try:
            import wandb

            self.run = wandb.init(
                project=config.WANDB_PROJECT,
                entity=config.WANDB_ENTITY,
                group=group,
                tags=tags,
                name=name,
                mode=config.WANDB_MODE,
                config=config_dict or {},
                reinit=True,
            )
        except Exception as e:  # never let tracking break training
            print(f"[tracking] wandb init failed, continuing without it: {e}")
            self.run = None
            self._enabled = False

    @property
    def active(self) -> bool:
        return self.run is not None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.active:
            return
        try:
            self.run.log(metrics, step=step)
        except Exception as e:
            print(f"[tracking] log failed: {e}")

    def log_summary(self, metrics: dict[str, Any]) -> None:
        if not self.active:
            return
        try:
            for k, v in metrics.items():
                self.run.summary[k] = v
        except Exception as e:
            print(f"[tracking] summary failed: {e}")

    def finish(self) -> None:
        if self.active:
            try:
                self.run.finish()
            except Exception:
                pass
            self.run = None

    def __enter__(self) -> "Tracker":
        return self

    def __exit__(self, *exc) -> None:
        self.finish()


# --------------------------------------------------------------------------
# Durable result records
# --------------------------------------------------------------------------
def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def save_result(name: str, payload: dict, merge: bool = True) -> Path:
    """Write a result record to results/<name>.json.

    Kept flat and human-readable so a comparison table can be rebuilt from
    these files alone, with no wandb access.
    """
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.json"

    record = {
        "name": name,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "config": {
            "image_encoder": config.IMAGE_ENCODER,
            "audio_encoder": config.AUDIO_ENCODER,
            "embedding_dim": config.EMBEDDING_DIM,
            "pooling": config.POOLING,
            "audio_mask_padding": config.AUDIO_MASK_PADDING,
            "split_seed": config.SPLIT_SEED,
            "test_speakers": config.TEST_SPEAKERS,
        },
        **payload,
    }

    if merge and path.exists():
        try:
            old = json.loads(path.read_text())
            old.update(record)
            record = old
        except json.JSONDecodeError:
            pass

    path.write_text(json.dumps(record, indent=2))
    print(f"[results] wrote {path}")
    return path
