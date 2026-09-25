"""Training-loop template. Copy this, rename it, fill in the TODOs.

It wires up the pieces everyone needs — data, config, tracking, result records
— so an experiment is comparable from the first commit. The only parts left
blank are the model-specific ones.

    cp src/associative_learning/train_template.py experiments/train_core.py

Run:
    uv run experiments/train_core.py --group beta-sweep --tag <you> --tag core
"""

from __future__ import annotations

import argparse

import numpy as np

from associative_learning import config, data, tracking


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # `group`/`tags`/`name` are per-experiment, so they are CLI flags rather
    # than .env entries (see TASKS.md section F).
    p.add_argument("--group", default=None, help="one experiment or sweep")
    p.add_argument("--tag", action="append", default=[],
                   help="repeatable; use for <yourname> and workstream")
    p.add_argument("--name", default=None, help="run name")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check wiring (does not write results)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    steps = 5 if args.smoke else args.steps

    # --- data ------------------------------------------------------------
    img_tr, aud_tr = data.load_all("train")
    img_te, aud_te = data.load_all("test")
    data.assert_disjoint_speakers(aud_tr, aud_te)  # cheap guard against leaks

    # --- model (TODO: replace with your core / baseline) ------------------
    # Placeholders so the template runs end-to-end before the model exists.
    state = None   # e.g. your symmetric W initialisation
    params = {}    # e.g. flax/equinox parameter tree
    assert state is None or params is not None  # keep linters quiet until used
    rng = np.random.default_rng(args.seed)

    # --- tracking --------------------------------------------------------
    run_config = {
        "steps": steps, "batch": args.batch, "seed": args.seed,
        "embedding_dim": config.EMBEDDING_DIM, "pooling": config.POOLING,
        "audio_mask_padding": config.AUDIO_MASK_PADDING,
    }
    with tracking.Tracker(name=args.name, group=args.group,
                          tags=args.tag, config_dict=run_config) as tr:
        for step in range(steps):
            # sample a digit-balanced batch of pairs
            x_img, x_aud, labels = data.sample_pairs(
                img_tr, aud_tr, n=args.batch, rng=rng
            )

            # TODO: training step.
            #   - EqProp: free phase, then +/- nudged phases; use METRIC_* below
            #   - baselines: your own objective
            metrics = {
                tracking.METRIC_STEP: step,
                tracking.METRIC_LOSS: float("nan"),
                # log these as soon as the core exists — they reveal failure
                # before the loss does:
                # tracking.METRIC_ITERS_FREE: ...,
                # tracking.METRIC_ITERS_NUDGED: ...,
                # tracking.METRIC_DIVERGED: ...,
                # tracking.METRIC_ENERGY_FREE: ...,
                # tracking.METRIC_ENERGY_NUDGED: ...,
                # tracking.METRIC_GRAD_SIGNAL: ...,
                # tracking.METRIC_BETA: ...,
            }
            tr.log(metrics, step=step)

            if step % max(1, steps // 10) == 0:
                print(f"step {step}/{steps} {metrics}")

        # --- evaluation + durable record ---------------------------------
        # Anything that could appear in the writeup must also be written here,
        # not only to wandb — this is what makes a number reproducible.
        eval_metrics = {
            "n_steps": steps,
            "n_pairs_seen": steps * args.batch,
            # "acc_img2aud": ...,  "acc_aud2img": ...,
        }
        tr.log_summary(eval_metrics)

    if not args.smoke:
        tracking.save_result(
            args.name or "unnamed",
            {"metrics": eval_metrics, "config_overrides": run_config},
        )
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
