"""InfoNCE dual-encoder baselines: accuracy vs retained fraction.

Trains `infonce_clean` (clean train pairs) and `infonce_degtrained` (degraded
train cues from `harness.build_train_cues`, paired with clean targets), then
scores both with `harness.score` on the same cues, metrics, n and seeds as
`results/baseline_linear.json`. See `baselines/infonce.py` for the design
(label-aware positives, retrieval decode into the target's prepared space).

Writes `results/baseline_infoNCE.json` via `tracking.save_result` (per-seed rows
plus mean / std per point), and a gitignored `.csv` / `.png`. The plot overlays
`linear_degtrained` from `results/baseline_linear.json` when that file exists.

The degraded cues are cached in `data/degraded/` by the linear run, so no
re-encoding is needed for the default n / seeds. Only JAX touches the GPU then;
set XLA_PYTHON_CLIENT_PREALLOCATE=false anyway (torch loads if a cache misses).

    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run experiments/run_infonce_baseline.py
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run experiments/run_infonce_baseline.py --seeds 0 1 2
    uv run experiments/run_infonce_baseline.py --n 200 --retain 1.0 0.5 \\
        --n-train-degraded 500 --steps 200 --skip-sanity          # smoke run
    uv run experiments/run_infonce_baseline.py --decode ridge --positives diag   # ablations
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from associative_learning import config, data, degrade, harness, tracking  # noqa: E402
from associative_learning.baselines import infonce  # noqa: E402
from run_linear_baseline import _write_csv, aggregate  # noqa: E402  (same row format)

RESULT_NAME = "baseline_infoNCE"
METHODS = ("infonce_clean", "infonce_degtrained")
REFERENCE = ("linear_degtrained", "baseline_linear.json")
SERIES = {"infonce_clean": "#2a78d6", "infonce_degtrained": "#1baf7a"}
REF_COLOR = "0.45"
CUE_DIRECTION = {"image": "img2aud", "audio": "aud2img"}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    d = infonce.InfoNCEConfig()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # --- protocol: identical to run_linear_baseline.py ----------------------
    p.add_argument("--full", action="store_true",
                   help="use the complete image (10k) and audio (6k) test sets")
    p.add_argument("--n", type=int, default=harness.DEFAULT_N,
                   help="label-stratified test subsample size per modality")
    p.add_argument("--retain", type=float, nargs="+", default=list(harness.DEFAULT_RETAIN))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="test subsample / mask / training seeds; aggregated as mean and std")
    p.add_argument("--n-train-degraded", type=int, default=harness.DEFAULT_N_TRAIN_DEGRADED,
                   help="label-stratified TRAIN subsample per modality for infonce_degtrained")
    p.add_argument("--degradations", nargs="+",
                   default=[*harness.DEGRADATIONS["image"], *harness.DEGRADATIONS["audio"]],
                   choices=[*degrade.IMAGE_KINDS, *degrade.AUDIO_MASKS])
    p.add_argument("--reference", default=REFERENCE[1],
                   help="results/ file whose linear_degtrained curve the plot overlays")
    p.add_argument("--out", default=RESULT_NAME,
                   help="result name: writes results/<out>.json / .csv / .png")
    p.add_argument("--skip-sanity", action="store_true",
                   help="skip the clean re-encode cosine check (faster reruns)")
    # --- model / training ---------------------------------------------------
    p.add_argument("--dim", type=int, default=d.dim, help="shared embedding size")
    p.add_argument("--hidden", type=int, default=d.hidden, help="head hidden width; 0 = linear")
    p.add_argument("--steps", type=int, default=d.steps)
    p.add_argument("--batch", type=int, default=d.batch)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--tau-init", type=float, default=d.tau_init)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default=d.lr_schedule)
    p.add_argument("--clean-frac", type=float, default=d.clean_frac,
                   help="infonce_degtrained: share of each batch from clean train pairs")
    p.add_argument("--positives", choices=infonce.POSITIVES, default=d.positives,
                   help="label = all same-digit items are positives; diag = plain CLIP")
    p.add_argument("--decode", choices=infonce.DECODES, default=d.decode,
                   help="how shared-space codes become target prepared vectors")
    p.add_argument("--bank-size", type=int, default=d.bank_size,
                   help="clean train items per modality in the retrieval / ridge decode bank")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    # --- tracking -----------------------------------------------------------
    p.add_argument("--group", default=None, help="wandb group (one experiment / sweep)")
    p.add_argument("--tag", action="append", default=[], help="repeatable wandb tag")
    return p.parse_args(argv)


def _cfg(args: argparse.Namespace, seed: int) -> infonce.InfoNCEConfig:
    return infonce.InfoNCEConfig(
        dim=args.dim, hidden=args.hidden, steps=args.steps, batch=args.batch, lr=args.lr,
        weight_decay=args.weight_decay, tau_init=args.tau_init, positives=args.positives,
        lr_schedule=args.lr_schedule, clean_frac=args.clean_frac,
        decode=args.decode, bank_size=args.bank_size, seed=seed,
    )


def _split_degradations(names: list[str]) -> dict[str, tuple[str, ...]]:
    return {
        "image": tuple(d for d in names if d in degrade.IMAGE_KINDS),
        "audio": tuple(d for d in names if d in degrade.AUDIO_MASKS),
    }


def _best_fill(rows: list[dict], metric: str = "centroid") -> dict[tuple, dict]:
    """(method, degradation, direction, r) -> row with the better fill."""
    best: dict[tuple, dict] = {}
    for c in rows:
        if c["metric"] != metric:
            continue
        key = (c["method"], c["degradation"], c["direction"], c["r"])
        if key not in best or c["acc"] > best[key]["acc"]:
            best[key] = c
    return best


def _reference_rows(name: str = REFERENCE[1]) -> list[dict]:
    path = config.RESULTS_DIR / name
    if not path.exists():
        return []
    rows = json.loads(path.read_text()).get("aggregate", [])
    return [r for r in rows if r.get("method") == REFERENCE[0]]


def _plot(path: Path, agg: list[dict], degradations: dict[str, tuple[str, ...]],
          floor: float, title: str, reference: str = REFERENCE[1]) -> None:
    """One panel per degradation, centroid metric, better fill at each point."""
    import matplotlib.pyplot as plt

    best = _best_fill(agg + _reference_rows(reference))
    panels = [(m, d) for m in ("image", "audio") for d in degradations[m]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.2),
                             sharey=True, squeeze=False)
    for (modality, deg), ax in zip(panels, axes[0], strict=True):
        direction = CUE_DIRECTION[modality]
        for method, color, ls in [*((m, c, "-") for m, c in SERIES.items()),
                                  (REFERENCE[0], REF_COLOR, "--")]:
            pts = sorted((r for k, r in best.items()
                          if k[0] == method and k[1] == deg and k[2] == direction),
                         key=lambda r: r["r"])
            if not pts:
                continue
            ax.errorbar([p["r"] for p in pts], [p["acc"] for p in pts],
                        yerr=[p.get("std", 0.0) for p in pts], color=color, ls=ls,
                        marker="o", ms=4, lw=1.6, capsize=2, label=method)
        ax.axhline(floor, color="0.6", ls=":", lw=1, label=f"chance ({floor:.2f})")
        ax.set_title(f"{direction}: {modality} {deg}")
        ax.set_xlabel("retained fraction r")
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0.0, 1.04)
        ax.grid(True, alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("centroid accuracy (better fill)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    degradations = _split_degradations(args.degradations)
    harness.check_degradations(degradations)
    print("=" * 62)
    print("InfoNCE dual-encoder baselines")
    print("=" * 62)

    img_tr, aud_tr = data.load_all("train")
    Xi, yi = np.asarray(img_tr.embeddings), img_tr.label
    Ya, ya = np.asarray(aud_tr.embeddings), aud_tr.label

    tracker = tracking.Tracker(
        name="baseline_infonce", group=args.group, tags=args.tag or None,
        config_dict={**_cfg(args, args.seeds[0]).to_dict(), "seeds": args.seeds, "n": args.n},
    )
    rows: list[dict] = []
    per_seed: dict[str, dict] = {}
    with tracker:
        for i, seed in enumerate(args.seeds):
            print(f"--- seed {seed} ---")
            cues = harness.build_test_cues(n=args.n, retain=tuple(args.retain), seed=seed,
                                           full=args.full,
                                           skip_sanity=args.skip_sanity or i > 0,
                                           degradations=degradations)
            cfg = _cfg(args, seed)
            models: dict[str, infonce.InfoNCEModel] = {}
            fit_seconds: dict[str, float] = {}
            if "infonce_clean" in args.methods:
                print("  [fit] infonce_clean: heads on clean train pairs")
                t0 = time.perf_counter()
                models["infonce_clean"] = infonce.fit_clean(Xi, yi, Ya, ya, cfg, tracker)
                fit_seconds["infonce_clean"] = time.perf_counter() - t0
            if "infonce_degtrained" in args.methods:
                tc = harness.build_train_cues(n=args.n_train_degraded, seed=seed,
                                              degradations=degradations)
                print(f"  [fit] infonce_degtrained: {len(tc.image)} image / "
                      f"{len(tc.audio)} audio degraded train cues")
                t0 = time.perf_counter()
                models["infonce_degtrained"] = infonce.fit_degtrained(
                    tc.image, tc.image_y, tc.audio, tc.audio_y, Xi, yi, Ya, ya, cfg, tracker)
                fit_seconds["infonce_degtrained"] = time.perf_counter() - t0

            seed_rows: list[dict] = []
            for name, model in models.items():
                print(f"  [score] {name} (final loss {model.history[-1]['loss']:.3f}, "
                      f"tau {model.tau:.3f}, fit {fit_seconds[name]:.0f}s)")
                seed_rows += [{"method": name, **r} for r in harness.score(cues, model)]
            rows += [{"seed": seed, **r} for r in seed_rows]
            per_seed[str(seed)] = {
                "sanity": cues.sanity,
                "fit_seconds": fit_seconds,
                "history": {k: m.history for k, m in models.items()},
                "tau": {k: m.tau for k, m in models.items()},
                "rows": seed_rows,
            }

        agg = aggregate(rows)
        floor = 1.0 / config.NUM_DIGITS
        tracker.log_summary({
            f"{r['method']}/{r['direction']}/{r['degradation']}/{r['impute']}/"
            f"r{r['r']}/{r['metric']}": r["acc"] for r in agg
        })

    payload = {
        "methods": sorted({r["method"] for r in rows}),
        "n_image": len(cues.image_y),
        "n_audio": len(cues.audio_y),
        "full": args.full,
        "seeds": list(args.seeds),
        "retain": [float(r) for r in sorted(args.retain, reverse=True)],
        "degradations": {k: list(v) for k, v in degradations.items()},
        "n_train_degraded": args.n_train_degraded,
        "train_retain": list(harness.TRAIN_RETAIN),
        "train_seed_offset": harness.TRAIN_SEED_OFFSET,
        "model": {k: v for k, v in _cfg(args, 0).to_dict().items() if k != "seed"},
        "floor": {"chance": floor},
        "std_ddof": 1,
        "aggregate": agg,
        "per_seed": per_seed,
    }
    tracking.save_result(args.out, payload, merge=False)

    out = config.RESULTS_DIR
    _write_csv(out / f"{args.out}.csv", agg)
    seeds = ", ".join(str(s) for s in args.seeds)
    _plot(out / f"{args.out}.png", agg, degradations, floor,
          f"InfoNCE baselines vs linear_degtrained "
          f"(n={payload['n_image']} per modality, seeds {seeds})", args.reference)
    print(f"  [write] {out / args.out}.csv / .png")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
