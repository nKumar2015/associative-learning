"""Linear map + imputation baselines: accuracy vs retained fraction.

Fits two ridge maps (`linear_clean` on clean train pairs, `linear_degtrained`
on degraded train cues), degrades held-out test inputs in pixel / fbank space,
re-encodes them, and scores retrieval in the other modality. Default is a
1,000-per-modality subsample; pass `--full` for the complete test sets.

    uv run experiments/run_linear_baseline.py
    uv run experiments/run_linear_baseline.py --full
    uv run experiments/run_linear_baseline.py --n 200 --retain 1.0 0.5
    uv run experiments/run_linear_baseline.py --degradations patch time
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from associative_learning import config, degrade, harness

METHODS = ("linear_clean", "linear_degtrained")
# Validated categorical slots 1-4 (dataviz palette); marker = fill as a second cue.
SERIES = {
    ("linear_clean", "none"): ("#2a78d6", "o"),
    ("linear_clean", "mean"): ("#eb6834", "s"),
    ("linear_degtrained", "none"): ("#1baf7a", "^"),
    ("linear_degtrained", "mean"): ("#eda100", "D"),
}
FILL_NAME = {"none": "zero/silence fill", "mean": "mean fill"}
METRIC_STYLE = {"centroid": "-", "nn": "--"}
CUE_DIRECTION = {"image": ("img2aud", "img2img"), "audio": ("aud2img", "aud2aud")}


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
    p.add_argument("--degradations", nargs="+",
                   default=[*harness.DEGRADATIONS["image"], *harness.DEGRADATIONS["audio"]],
                   choices=[*degrade.IMAGE_MASKS, *degrade.AUDIO_MASKS],
                   help="degradations to run; needs at least one image and one audio type")
    p.add_argument("--skip-sanity", action="store_true",
                   help="skip the clean re-encode cosine check (faster reruns)")
    return p.parse_args(argv)


def _split_degradations(names: list[str]) -> dict[str, tuple[str, ...]]:
    return {
        "image": tuple(d for d in names if d in degrade.IMAGE_MASKS),
        "audio": tuple(d for d in names if d in degrade.AUDIO_MASKS),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _series(rows: list[dict], **match) -> tuple[list[float], list[float], list[float]]:
    sel = sorted(
        (c for c in rows if all(c[k] == v for k, v in match.items())),
        key=lambda c: c["r"],
    )
    return [c["r"] for c in sel], [c["acc"] for c in sel], [c.get("std", 0.0) for c in sel]


def _best_fill(rows: list[dict]) -> list[dict]:
    """Within-modality rows reduced to the better fill at each point."""
    best: dict[tuple, dict] = {}
    for c in rows:
        key = (c["degradation"], c["direction"], c["metric"], c["r"])
        if key not in best or c["acc"] > best[key]["acc"]:
            best[key] = c
    return list(best.values())


def _plot(
    path: Path, curves: list[dict], within: list[dict],
    degradations: dict[str, tuple[str, ...]], floor: float, title: str,
) -> None:
    """One panel per degradation; centroid solid, nn dashed, grey = own modality, no map."""
    import matplotlib.pyplot as plt

    panels = [(m, d) for m in ("image", "audio") for d in degradations[m]]
    ncols = max(len(degradations["image"]), len(degradations["audio"]))
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.4), sharey=True, squeeze=False)
    within = _best_fill(within)
    for ax in axes.flat:
        ax.set_visible(False)
    for (modality, deg), ax in zip(
        panels,
        [axes[0, i] for i in range(len(degradations["image"]))]
        + [axes[1, i] for i in range(len(degradations["audio"]))],
        strict=True,
    ):
        ax.set_visible(True)
        cross, own = CUE_DIRECTION[modality]
        for metric, ls in METRIC_STYLE.items():
            x, y, e = _series(within, degradation=deg, direction=own, metric=metric)
            ax.errorbar(x, y, yerr=e, ls=ls, color="0.6", lw=1, capsize=2,
                        label=f"own modality, no map (best fill), {metric}")
            for (method, impute), (color, marker) in SERIES.items():
                x, y, e = _series(curves, method=method, degradation=deg, direction=cross,
                                  impute=impute, metric=metric)
                if not x:
                    continue
                ax.errorbar(x, y, yerr=e, ls=ls, marker=marker, ms=5, lw=1.6, capsize=2,
                            color=color, label=f"{method}, {FILL_NAME[impute]}, {metric}")
        ax.axhline(floor, color="0.4", ls=":", lw=1, label=f"chance ({floor:.2f})")
        ax.set_title(f"{cross}: {modality} {deg}")
        ax.set_xlabel("retained fraction r")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0.0, 1.04)
        ax.grid(True, alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for row in axes:
        row[0].set_ylabel("accuracy (solid = centroid, dashed = 1-NN)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    degradations = _split_degradations(args.degradations)
    harness.check_degradations(degradations)
    print("=" * 62)
    print("Linear map + imputation baselines")
    print("=" * 62)
    result = harness.run(
        n=args.n,
        retain=tuple(args.retain),
        seed=args.seed,
        full=args.full,
        skip_sanity=args.skip_sanity,
        n_train_degraded=args.n_train_degraded,
        degradations=degradations,
    )

    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "linear_baseline.json"
    csv_path = out / "linear_baseline.csv"
    png_path = out / "linear_baseline.png"
    json_path.write_text(json.dumps(result, indent=2))
    within = [{"method": "within", **row} for row in result["within"]]
    _write_csv(csv_path, result["curves"] + within)
    _plot(png_path, result["curves"], result["within"], degradations,
          result["floor"]["chance"],
          f"Linear baselines, degraded-cue retrieval (n={result['n_image']}, seed {args.seed})")
    print(f"  [write] {json_path}")
    print(f"  [write] {csv_path}")
    print(f"  [write] {png_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
