"""Linear map + imputation baseline: accuracy vs retained fraction.

Fits a ridge map on clean train embeddings, degrades held-out test inputs in
pixel / fbank space, re-encodes them, and scores nearest-centroid retrieval
in the other modality. Default is a 1,000-per-modality subsample (CPU-friendly);
pass `--full` for the complete test sets.

    uv run experiments/run_linear_baseline.py
    uv run experiments/run_linear_baseline.py --full
    uv run experiments/run_linear_baseline.py --n 200 --retain 1.0 0.5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from associative_learning import config, harness


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true",
                   help="use the complete image (10k) and audio (6k) test sets")
    p.add_argument("--n", type=int, default=harness.DEFAULT_N,
                   help="label-stratified test subsample size per modality")
    p.add_argument("--retain", type=float, nargs="+", default=list(harness.DEFAULT_RETAIN),
                   help="retained fractions to sweep, e.g. 1.0 0.5 0.1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train-degraded", type=int, default=harness.DEFAULT_N_TRAIN_DEGRADED,
                   help="label-stratified TRAIN subsample per modality for linear_degtrained")
    p.add_argument("--skip-sanity", action="store_true",
                   help="skip the clean re-encode cosine check (faster reruns)")
    return p.parse_args(argv)


def _write_csv(path: Path, curves: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "r", "impute", "direction", "metric", "acc"])
        w.writeheader()
        w.writerows(curves)


def _plot(path: Path, curves: list[dict], within: list[dict], floor: float) -> None:
    import matplotlib.pyplot as plt

    # colour = direction, marker = fill, line style = method
    styles = {
        (method, direction, impute): (
            ("o" if impute == "none" else "s") + ("-" if method == "linear_clean" else "--"),
            "C0" if direction == "img2aud" else "C1",
            f"{method} {direction}, {'zero/silence' if impute == 'none' else 'mean'} fill",
        )
        for method in ("linear_clean", "linear_degtrained")
        for direction in ("img2aud", "aud2img")
        for impute in ("none", "mean")
    }
    panels = {
        "centroid": "nearest train-centroid accuracy",
        "nn": "1-NN test-gallery accuracy",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (metric, ylabel) in zip(axes, panels.items()):
        for (method, direction, impute), (fmt, color, label) in styles.items():
            rows = sorted(
                (c for c in curves
                 if c["method"] == method
                 and c["direction"] == direction and c["impute"] == impute
                 and c["metric"] == metric),
                key=lambda c: c["r"],
            )
            if not rows:
                continue
            ax.plot([c["r"] for c in rows], [c["acc"] for c in rows], fmt,
                    color=color, label=label)
        for direction, impute in sorted({(c["direction"], c["impute"]) for c in within}):
            rows = sorted(
                (c for c in within
                 if c["direction"] == direction and c["impute"] == impute
                 and c["metric"] == metric),
                key=lambda c: c["r"],
            )
            fmt = "-" if impute == "none" else "--"
            ax.plot([c["r"] for c in rows], [c["acc"] for c in rows], fmt,
                    color="0.6", lw=0.8, label=f"{direction} (no map), {impute} fill")
        ax.axhline(floor, color="0.5", ls=":", lw=1, label=f"chance ({floor:.2f})")
        ax.set_xlabel("retained fraction")
        ax.set_ylabel(ylabel)
        ax.set_title(f"metric: {metric}")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0.0, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].legend(frameon=False, fontsize=6)
    fig.suptitle("Linear map + imputation — degraded-cue retrieval")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print("=" * 62)
    print("Linear map + imputation baseline")
    print("=" * 62)
    result = harness.run(
        n=args.n,
        retain=tuple(args.retain),
        seed=args.seed,
        full=args.full,
        skip_sanity=args.skip_sanity,
        n_train_degraded=args.n_train_degraded,
    )

    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "linear_baseline.json"
    csv_path = out / "linear_baseline.csv"
    png_path = out / "linear_baseline.png"
    json_path.write_text(json.dumps(result, indent=2))
    _write_csv(csv_path, result["curves"] + result["within"])
    _plot(png_path, result["curves"], result["within"], result["floor"]["chance"])
    print(f"  [write] {json_path}")
    print(f"  [write] {csv_path}")
    print(f"  [write] {png_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
