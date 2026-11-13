"""Linear map + imputation baselines: accuracy vs retained fraction.

Fits two ridge maps (`linear_clean` on clean train pairs, `linear_degtrained`
on degraded train cues), degrades held-out test inputs in pixel / fbank space,
re-encodes them, and scores retrieval in the other modality. Default is a
1,000-per-modality subsample; pass `--full` for the complete test sets.

Writes `results/baseline_linear.json` via `tracking.save_result` (per-seed rows
plus mean / std per point), and a gitignored `.csv` / `.png` of the aggregate.

    uv run experiments/run_linear_baseline.py --seeds 0 1 2
    uv run experiments/run_linear_baseline.py --full
    uv run experiments/run_linear_baseline.py --n 200 --retain 1.0 0.5 --n-train-degraded 500
    uv run experiments/run_linear_baseline.py --degradations patch time
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from associative_learning import config, degrade, harness, tracking

RESULT_NAME = "baseline_linear"
METHODS = ("linear_clean", "linear_degtrained")
AGG_KEYS = ("method", "degradation", "impute", "direction", "metric", "r")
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
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="test subsample / mask seeds; aggregated as mean and std")
    p.add_argument("--n-train-degraded", type=int, default=harness.DEFAULT_N_TRAIN_DEGRADED,
                   help="label-stratified TRAIN subsample per modality for linear_degtrained")
    p.add_argument("--degradations", nargs="+",
                   default=[*harness.DEGRADATIONS["image"], *harness.DEGRADATIONS["audio"]],
                   choices=[*degrade.IMAGE_KINDS, *degrade.AUDIO_MASKS],
                   help="degradations to run; needs at least one image and one audio type")
    p.add_argument("--out", default=RESULT_NAME,
                   help="result name: writes results/<out>.json / .csv / .png")
    p.add_argument("--skip-sanity", action="store_true",
                   help="skip the clean re-encode cosine check (faster reruns)")
    return p.parse_args(argv)


def _split_degradations(names: list[str]) -> dict[str, tuple[str, ...]]:
    return {
        "image": tuple(d for d in names if d in degrade.IMAGE_KINDS),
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


def aggregate(rows: list[dict]) -> list[dict]:
    """Mean and sample std (ddof=1; 0 for one seed) over seeds, per AGG_KEYS group."""
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in AGG_KEYS), []).append(row["acc"])
    out = []
    for key, accs in groups.items():
        a = np.asarray(accs)
        out.append({
            **dict(zip(AGG_KEYS, key, strict=True)),
            "acc": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "n_seeds": len(a),
        })
    return out


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    degradations = _split_degradations(args.degradations)
    harness.check_degradations(degradations)
    print("=" * 62)
    print("Linear map + imputation baselines")
    print("=" * 62)
    per_seed: dict[str, dict] = {}
    rows: list[dict] = []
    for i, seed in enumerate(args.seeds):
        print(f"--- seed {seed} ---")
        result = harness.run(
            n=args.n,
            retain=tuple(args.retain),
            seed=seed,
            full=args.full,
            # The re-encode check is per encode path, not per seed: once is enough.
            skip_sanity=args.skip_sanity or i > 0,
            n_train_degraded=args.n_train_degraded,
            degradations=degradations,
        )
        seed_rows = result["curves"] + [{"method": "within", **r} for r in result["within"]]
        rows += [{"seed": seed, **r} for r in seed_rows]
        per_seed[str(seed)] = {
            k: result[k] for k in (
                "full_cue", "full_cue_nn", "sanity", "train_encode_seconds", "floor",
            )
        } | {"rows": seed_rows}

    agg = aggregate(rows)
    first = per_seed[str(args.seeds[0])]
    payload = {
        "methods": list(METHODS),
        "n_image": result["n_image"],
        "n_audio": result["n_audio"],
        "full": args.full,
        "seeds": list(args.seeds),
        "retain": result["retain"],
        "degradations": result["degradations"],
        "n_train_degraded": result["n_train_degraded"],
        "train_retain": result["train_retain"],
        "train_seed_offset": harness.TRAIN_SEED_OFFSET,
        "sanity": {s: v["sanity"] for s, v in per_seed.items() if v["sanity"]},
        "floor": first["floor"],
        "std_ddof": 1,
        "aggregate": agg,
        "per_seed": per_seed,
    }
    tracking.save_result(args.out, payload)

    out = config.RESULTS_DIR
    csv_path = out / f"{args.out}.csv"
    png_path = out / f"{args.out}.png"
    _write_csv(csv_path, agg)
    seeds = ", ".join(str(s) for s in args.seeds)
    _plot(png_path, [r for r in agg if r["method"] != "within"],
          [r for r in agg if r["method"] == "within"], degradations,
          first["floor"]["chance"],
          f"Linear baselines, degraded-cue retrieval "
          f"(n={result['n_image']} per modality, mean ± std over seeds {seeds})")
    print(f"  [write] {csv_path}")
    print(f"  [write] {png_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
