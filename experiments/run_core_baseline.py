"""EqProp core on the degradation harness: accuracy vs retained fraction.

Trains the symmetric EqProp core (`eqprop.py`) and scores it with
`harness.score` on the same cues, metrics, n and seeds as the linear and InfoNCE
baselines, so all three land in one comparable table.

Two variants, mirroring the baselines:

* `core_clean`: trained on clean, label-matched TRAIN pairs, both directions
  per pair (exactly what `train_core.py` does).
* `core_degtrained`: trained on the degraded TRAIN cues from
  `harness.build_train_cues`. img->aud steps on (degraded image, clean audio)
  pairs and aud->img on (degraded audio, clean image) pairs, through the
  directional EqProp loss, so the core never learns to reconstruct a degraded
  cue. This is the head-to-head with `infonce_degtrained`.

Prediction is the free phase: clamp the prepared cue, relax to equilibrium and
read `tanh` of the other block (what the training loss compares to the target).
Convergence on the TEST cues (mean iterations, fraction hitting the cap) is
recorded per cue set, since degraded cues are where relaxation may struggle.

Writes `results/<out>.json` via `tracking.save_result`, plus a gitignored
`.csv` / `.png` overlaying `infonce_degtrained` and `linear_degtrained` from the
reference result files.

    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run experiments/run_core_baseline.py \\
        --seeds 0 1 2 --degradations patch occlusion pixel noise time truncation freq
    uv run experiments/run_core_baseline.py --n 200 --retain 1.0 0.5 \\
        --n-train-degraded 500 --steps 50 --skip-sanity --out core_smoke   # smoke run
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from run_infonce_baseline import _best_fill  # noqa: E402
from run_linear_baseline import _write_csv, aggregate  # noqa: E402  (same row format)

from associative_learning import config, data, degrade, eqprop, harness, prep, tracking  # noqa: E402

RESULT_NAME = "baseline_core"
METHODS = ("core_clean", "core_degtrained")
REFERENCES = (
    ("infonce_degtrained", "baseline_infoNCE_all7.json", "#1baf7a"),
    ("linear_degtrained", "baseline_linear_all7.json", "0.45"),
)
SERIES = {"core_clean": "#8a63d2", "core_degtrained": "#d2463c"}
CUE_DIRECTION = {"image": "img2aud", "audio": "aud2img"}
PREDICT_CHUNK = 1000


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true",
                   help="use the complete image (10k) and audio (6k) test sets")
    p.add_argument("--n", type=int, default=harness.DEFAULT_N,
                   help="label-stratified test subsample size per modality")
    p.add_argument("--retain", type=float, nargs="+", default=list(harness.DEFAULT_RETAIN))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="test subsample / mask / training seeds; aggregated as mean and std")
    p.add_argument("--n-train-degraded", type=int, default=harness.DEFAULT_N_TRAIN_DEGRADED,
                   help="label-stratified TRAIN subsample per modality for core_degtrained")
    p.add_argument("--degradations", nargs="+",
                   default=[*harness.DEGRADATIONS["image"], *harness.DEGRADATIONS["audio"]],
                   choices=[*degrade.IMAGE_KINDS, *degrade.AUDIO_MASKS])
    p.add_argument("--skip-sanity", action="store_true",
                   help="skip the clean re-encode cosine check (faster reruns)")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    # --- core (defaults match train_core.py) ----------------------------------
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--clean-frac", type=float, default=0.0,
                   help="core_degtrained: fraction of each batch whose source cue is a "
                        "clean train item (from the full clean set). Clean cues are only "
                        "~4%% of the degraded train cues otherwise")
    p.add_argument("--beta", type=float, default=config.CORE_BETA)
    p.add_argument("--eta", type=float, default=config.CORE_ETA)
    p.add_argument("--lr", type=float, default=config.CORE_LR)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                   help="cosine: linear warmup over 5%% of steps, then cosine decay to 0")
    p.add_argument("--weight-decay", type=float, default=config.CORE_WEIGHT_DECAY)
    p.add_argument("--max-iters", type=int, default=config.CORE_MAX_ITERS)
    p.add_argument("--tol", type=float, default=config.CORE_TOL)
    p.add_argument("--init-gain", type=float, default=config.CORE_INIT_GAIN)
    p.add_argument("--hidden", type=int, default=0,
                   help="free hidden units appended to the joint state (0 = none)")
    p.add_argument("--hidden-act", choices=("hardsig", "tanh"), default="hardsig",
                   help="hidden-unit activation (tanh stays ~linear at this scale)")
    p.add_argument("--energy", choices=("tanh", "quadratic"), default="tanh")
    p.add_argument("--no-symmetric", action="store_true",
                   help="plain (one-sided) nudging instead of symmetric (ablation)")
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply prepared cues/targets by this before the core (and "
                        "divide predictions after). Prepared embeddings are unit-norm "
                        "over 768-d (~0.036 per element), so at 1.0 tanh is ~linear")
    p.add_argument("--diag-every", type=int, default=100)
    p.add_argument("--eig-floor", default="auto",
                   help="lower bound on W's eigenvalues, enforced after every step: "
                        "'auto' = eqprop.auto_eig_floor(eta) (keeps Euler stable), "
                        "'none' = unconstrained, or a number")
    # --- output / tracking ------------------------------------------------------
    p.add_argument("--save-core", action="store_true",
                   help="save each trained core to $CHECKPOINT_DIR (default checkpoints/)"
                        "/<out>_<method>_s<seed>.eqx")
    p.add_argument("--out", default=RESULT_NAME,
                   help="result name: writes results/<out>.json / .csv / .png")
    p.add_argument("--group", default=None, help="wandb group (one experiment / sweep)")
    p.add_argument("--tag", action="append", default=[], help="repeatable wandb tag")
    return p.parse_args(argv)


def _split_degradations(names: list[str]) -> dict[str, tuple[str, ...]]:
    return {
        "image": tuple(d for d in names if d in degrade.IMAGE_KINDS),
        "audio": tuple(d for d in names if d in degrade.AUDIO_MASKS),
    }


def _core_cfg(args: argparse.Namespace) -> dict:
    return {
        "steps": args.steps, "batch": args.batch, "beta": args.beta, "eta": args.eta,
        "lr": args.lr, "lr_schedule": args.lr_schedule, "clean_frac": args.clean_frac, "weight_decay": args.weight_decay, "max_iters": args.max_iters,
        "tol": args.tol, "init_gain": args.init_gain, "energy": args.energy,
        "symmetric": not args.no_symmetric, "state_dim": eqprop.N + args.hidden,
        "hidden": args.hidden, "hidden_act": args.hidden_act,
        "eig_floor": eig_floor(args.eig_floor, args.eta), "scale": args.scale,
    }


def eig_floor(value: str, eta: float) -> float | None:
    """Parse --eig-floor: 'auto', 'none' or a number."""
    if value == "auto":
        return eqprop.auto_eig_floor(eta)
    if value == "none":
        return None
    return float(value)


# --------------------------------------------------------------------------
# Harness method
# --------------------------------------------------------------------------
class CoreMethod:
    """Harness method: raw cue -> free-phase prediction in the target's prepared space."""

    def __init__(self, core: eqprop.SymmetricCore, means: prep.Prep, args: argparse.Namespace):
        self.core = core
        self.means = means
        self.scale = args.scale
        mode, max_iters, tol, eta = args.energy, args.max_iters, args.tol, args.eta

        @functools.partial(jax.jit, static_argnums=2)
        def run(core, x, src_is_img):
            def one(src):
                s0, clamp, _, _ = eqprop.core_direction(core, src, jnp.zeros_like(src),
                                                        jnp.asarray(src_is_img))
                r = eqprop.relax(core, s0, clamp, beta=0.0, max_iters=max_iters,
                                 tol=tol, eta=eta, mode=mode)
                out = eqprop.output_block(r.s, src.shape[-1], src_is_img)
                return eqprop.activation(out, mode), r.iters, r.diverged
            return jax.vmap(one)(x)

        self._run = run
        self.convergence: list[dict] = []  # one entry per predicted cue set

    def _predict(self, raw: np.ndarray, src_is_img: bool) -> np.ndarray:
        mean = self.means.image_mean if src_is_img else self.means.audio_mean
        x = prep.apply_prep(np.asarray(raw, dtype=np.float32), mean.astype(np.float32))
        x = x * np.float32(self.scale)
        preds, iters, div = [], [], []
        for i in range(0, len(x), PREDICT_CHUNK):
            p, it, dv = self._run(self.core, jnp.asarray(x[i:i + PREDICT_CHUNK]), src_is_img)
            preds.append(np.asarray(p, dtype=np.float64))
            iters.append(np.asarray(it))
            div.append(np.asarray(dv))
        it, dv = np.concatenate(iters), np.concatenate(div)
        self.convergence.append({
            "direction": "img2aud" if src_is_img else "aud2img",
            "iters_mean": float(it.mean()), "diverged_frac": float(dv.mean()),
        })
        return np.concatenate(preds) / self.scale

    def predict_i2a(self, raw_image: np.ndarray) -> np.ndarray:
        return self._predict(raw_image, True)

    def predict_a2i(self, raw_audio: np.ndarray) -> np.ndarray:
        return self._predict(raw_audio, False)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _maybe_save(core, args, method: str, seed: int) -> None:
    if args.save_core:
        root = Path(os.getenv("CHECKPOINT_DIR", config.PROJECT_ROOT / "checkpoints"))
        path = root / f"{args.out}_{method}_s{seed}.eqx"
        path.parent.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(path, core)
        print(f"    saved {path}")


def _as_embeddings(x: np.ndarray, y: np.ndarray) -> data.Embeddings:
    return data.Embeddings(embeddings=x, label=np.asarray(y, dtype=np.int32),
                           key=np.arange(len(y)))


def _train(next_batch, directional: bool, args, seed: int, tracker, tag: str):
    """AdamW on the EqProp gradient; `next_batch(rng)` yields the step's arrays."""
    core = eqprop.init_core(jax.random.PRNGKey(seed), gain=args.init_gain,
                            n_hidden=args.hidden, hidden_act=args.hidden_act)
    lr = args.lr
    if args.lr_schedule == "cosine":
        lr = optax.warmup_cosine_decay_schedule(
            0.0, args.lr, warmup_steps=max(1, args.steps // 20), decay_steps=args.steps)
    opt = optax.adamw(learning_rate=lr, weight_decay=args.weight_decay)
    state = opt.init(core)
    train_step, _ = eqprop.make_train_step(
        opt, algo="eqprop", symmetric=not args.no_symmetric, beta=args.beta,
        mode=args.energy, max_iters=args.max_iters, tol=args.tol, eta=args.eta,
        directional=directional, min_eig=eig_floor(args.eig_floor, args.eta),
    )
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    for step in range(1, args.steps + 1):
        core, state, loss, info = train_step(core, state, *next_batch(rng))
        if step % args.diag_every == 0 or step == args.steps or step == 1:
            rec = {
                "step": step, "loss": float(loss),
                "iters_free": float(jnp.mean(info.iters_free)),
                "diverged_frac": float(jnp.mean(info.diverged_free)),
                "spectral_radius": eqprop.spectral_radius(core),
            }
            if not np.isfinite(rec["loss"]):
                raise FloatingPointError(f"{tag} loss is not finite at step {step}: {rec}")
            history.append(rec)
            tracker.log({f"{tag}{k}": v for k, v in rec.items() if k != "step"}, step=step)
            print(f"    step {step}/{args.steps} loss={rec['loss']:.5f} "
                  f"iters={rec['iters_free']:.1f} div={rec['diverged_frac']:.3f} "
                  f"radius={rec['spectral_radius']:.2f}")
    return core, history


def fit_clean(img_tr, aud_tr, means, args, seed, tracker):
    def next_batch(rng):
        xi, xa, _ = data.sample_pairs(img_tr, aud_tr, n=args.batch, rng=rng)
        return (jnp.asarray(args.scale * prep.apply_prep(xi, means.image_mean),
                            dtype=jnp.float32),
                jnp.asarray(args.scale * prep.apply_prep(xa, means.audio_mean),
                            dtype=jnp.float32))
    return _train(next_batch, False, args, seed, tracker, "core_clean/")


def fit_degtrained(tc, img_tr, aud_tr, means, args, seed, tracker):
    img_c = _as_embeddings(prep.apply_prep(img_tr.embeddings, means.image_mean), img_tr.label)
    aud_c = _as_embeddings(prep.apply_prep(aud_tr.embeddings, means.audio_mean), aud_tr.label)
    img_d = _as_embeddings(prep.apply_prep(tc.image, means.image_mean), tc.image_y)
    aud_d = _as_embeddings(prep.apply_prep(tc.audio, means.audio_mean), tc.audio_y)

    n_clean = int(round(args.clean_frac * args.batch))

    def next_batch(rng):
        src_ia, tgt_ia, _ = data.sample_pairs(img_d, aud_c, n=args.batch - n_clean, rng=rng)
        tgt_ai, src_ai, _ = data.sample_pairs(img_c, aud_d, n=args.batch - n_clean, rng=rng)
        if n_clean:
            ci, ca, _ = data.sample_pairs(img_c, aud_c, n=n_clean, rng=rng)
            ci2, ca2, _ = data.sample_pairs(img_c, aud_c, n=n_clean, rng=rng)
            src_ia, tgt_ia = np.concatenate([src_ia, ci]), np.concatenate([tgt_ia, ca])
            tgt_ai, src_ai = np.concatenate([tgt_ai, ci2]), np.concatenate([src_ai, ca2])
        return tuple(jnp.asarray(args.scale * a, dtype=jnp.float32)
                     for a in (src_ia, tgt_ia, src_ai, tgt_ai))
    return _train(next_batch, True, args, seed, tracker, "core_degtrained/")


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def _reference_rows() -> list[dict]:
    rows: list[dict] = []
    for method, name, _ in REFERENCES:
        path = config.RESULTS_DIR / name
        if path.exists():
            rows += [r for r in json.loads(path.read_text()).get("aggregate", [])
                     if r.get("method") == method]
    return rows


def _plot(path: Path, agg: list[dict], degradations: dict[str, tuple[str, ...]],
          floor: float, title: str) -> None:
    """One panel per degradation, centroid metric, better fill at each point."""
    import matplotlib.pyplot as plt

    best = _best_fill(agg + _reference_rows())
    series = [*((m, c, "-") for m, c in SERIES.items()),
              *((m, c, "--") for m, _, c in REFERENCES)]
    panels = [(m, d) for m in ("image", "audio") for d in degradations[m]]
    ncols = max(len(degradations["image"]), len(degradations["audio"]))
    fig, axes = plt.subplots(2, ncols, figsize=(4.0 * ncols, 7.6), sharey=True, squeeze=False)
    used = set()
    for (modality, deg) in panels:
        row = 0 if modality == "image" else 1
        col = degradations[modality].index(deg)
        ax = axes[row, col]
        used.add((row, col))
        direction = CUE_DIRECTION[modality]
        for method, color, ls in series:
            pts = sorted((r for k, r in best.items()
                          if k[0] == method and k[1] == deg and k[2] == direction),
                         key=lambda r: r["r"])
            if pts:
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
    for r in range(2):
        for c in range(ncols):
            if (r, c) not in used:
                axes[r, c].set_visible(False)
        axes[r, 0].set_ylabel("centroid accuracy (better fill)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    degradations = _split_degradations(args.degradations)
    harness.check_degradations(degradations)
    print("=" * 62)
    print("EqProp core on the degradation harness")
    print("=" * 62)

    img_tr, aud_tr = data.load_all("train")
    means = prep.fit_prep(img_tr.embeddings, aud_tr.embeddings)

    tracker = tracking.Tracker(
        name="baseline_core", group=args.group, tags=args.tag or None,
        config_dict={**_core_cfg(args), "seeds": args.seeds, "n": args.n,
                     "methods": args.methods},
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
            methods: dict[str, CoreMethod] = {}
            history: dict[str, list[dict]] = {}
            fit_seconds: dict[str, float] = {}
            if "core_clean" in args.methods:
                print("  [fit] core_clean: EqProp on clean train pairs, both directions")
                t0 = time.perf_counter()
                core, history["core_clean"] = fit_clean(img_tr, aud_tr, means, args, seed,
                                                        tracker)
                fit_seconds["core_clean"] = time.perf_counter() - t0
                methods["core_clean"] = CoreMethod(core, means, args)
                _maybe_save(core, args, "core_clean", seed)
            if "core_degtrained" in args.methods:
                tc = harness.build_train_cues(n=args.n_train_degraded, seed=seed,
                                              degradations=degradations)
                print(f"  [fit] core_degtrained: {len(tc.image)} image / "
                      f"{len(tc.audio)} audio degraded train cues, directional")
                t0 = time.perf_counter()
                core, history["core_degtrained"] = fit_degtrained(
                    tc, img_tr, aud_tr, means, args, seed, tracker)
                fit_seconds["core_degtrained"] = time.perf_counter() - t0
                methods["core_degtrained"] = CoreMethod(core, means, args)
                _maybe_save(core, args, "core_degtrained", seed)

            seed_rows: list[dict] = []
            convergence: dict[str, dict] = {}
            for name, method in methods.items():
                print(f"  [score] {name} (fit {fit_seconds[name]:.0f}s)")
                seed_rows += [{"method": name, **r} for r in harness.score(cues, method)]
                conv = method.convergence
                convergence[name] = {
                    d: {
                        "iters_mean": float(np.mean([c["iters_mean"] for c in conv
                                                     if c["direction"] == d])),
                        "diverged_frac_max": float(max(c["diverged_frac"] for c in conv
                                                       if c["direction"] == d)),
                    }
                    for d in ("img2aud", "aud2img")
                }
                print(f"    convergence on test cues: {convergence[name]}")
            rows += [{"seed": seed, **r} for r in seed_rows]
            per_seed[str(seed)] = {
                "sanity": cues.sanity,
                "fit_seconds": fit_seconds,
                "history": history,
                "test_convergence": convergence,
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
        "model": _core_cfg(args),
        "prediction": "free phase, tanh of the output block",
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
          f"EqProp core vs baselines (n={payload['n_image']} per modality, seeds {seeds})")
    print(f"  [write] {out / args.out}.csv / .png")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
