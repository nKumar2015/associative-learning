"""Train the EqProp symmetric core. Copy of `train_template.py`, filled in.

Wires the core to the shared data API, tracking, and durable result records, so
a core run is comparable from the first commit (see TASKS.md section A/F).

    uv run python -m associative_learning.train_core \
        --group beta-sweep --tag <you> --tag core --beta 0.05 --steps 2000

Smoke-check the wiring in seconds (no results file, wandb optional):

    uv run python -m associative_learning.train_core --smoke --group smoke --tag <you>
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import optax

from associative_learning import config, data, eqprop, prep, tracking


def eig_floor(value: str, eta: float) -> float | None:
    """Parse --eig-floor: 'auto', 'none' or a number."""
    if value == "auto":
        return eqprop.auto_eig_floor(eta)
    if value == "none":
        return None
    return float(value)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # group/tags/name are per-experiment, so they are CLI flags rather than
    # .env entries (see TASKS.md section F).
    p.add_argument("--group", default=None, help="one experiment or sweep")
    p.add_argument("--tag", action="append", default=[],
                   help="repeatable; use for <yourname> and workstream")
    p.add_argument("--name", default=None, help="run name (default: core_<algo>)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check wiring (does not write results)")

    # --- core -------------------------------------------------------------
    p.add_argument("--algo", choices=("eqprop", "bptt"), default="eqprop")
    p.add_argument("--beta", type=float, default=config.CORE_BETA)
    p.add_argument("--eta", type=float, default=config.CORE_ETA)
    p.add_argument("--lr", type=float, default=config.CORE_LR)
    p.add_argument("--weight-decay", type=float, default=config.CORE_WEIGHT_DECAY)
    p.add_argument("--max-iters", type=int, default=config.CORE_MAX_ITERS)
    p.add_argument("--tol", type=float, default=config.CORE_TOL)
    p.add_argument("--init-gain", type=float, default=config.CORE_INIT_GAIN)
    p.add_argument("--hidden", type=int, default=0,
                   help="free hidden units appended to the joint state (0 = none)")
    p.add_argument("--hidden-act", choices=("hardsig", "tanh"), default="hardsig",
                   help="hidden-unit activation (tanh stays ~linear at this scale)")
    p.add_argument("--bptt-steps", type=int, default=40)
    p.add_argument("--eig-floor", default="auto",
                   help="lower bound on W's eigenvalues, enforced after every step: "
                        "'auto' = eqprop.auto_eig_floor(eta) (keeps Euler stable), "
                        "'none' = unconstrained, or a number")
    p.add_argument("--energy", choices=("tanh", "quadratic"), default="tanh")
    p.add_argument("--no-symmetric", action="store_true",
                   help="use plain one-sided nudging (ablation)")
    p.add_argument("--diag-every", type=int, default=50,
                   help="steps between (expensive) convergence diagnostics")
    p.add_argument("--eval-every", type=int, default=0,
                   help="steps between retrieval evals during training (0=off)")

    # --- evaluation -------------------------------------------------------
    p.add_argument("--eval-n", type=int, default=2000,
                   help="test samples per modality used for retrieval eval")
    p.add_argument("--no-eval", action="store_true",
                   help="skip the full-cue retrieval sanity check")
    return p.parse_args()


def _prepare_split(img, aud, means):
    """Apply the (train-fitted) prep to a whole split, as float32 arrays."""
    xi = prep.apply_prep(img.embeddings, means.image_mean).astype(np.float32)
    xa = prep.apply_prep(aud.embeddings, means.audio_mean).astype(np.float32)
    return xi, xa


def evaluate(core, img_te, aud_te, means, n, args) -> dict[str, float]:
    """Full-cue, unseen-item retrieval in both directions.

    A sanity floor, not the thesis: a single linear map already reaches ~0.94 on
    this task (TODO.md), so a core that merely ties the linear baseline here has
    not shown its advantage. Degraded cues (§B) are the real test.
    """
    rng = np.random.default_rng(args.seed + 1)
    xi, xa = _prepare_split(img_te, aud_te, means)

    def subsample(x, y, k):
        if len(x) <= k:
            return x, y
        idx = rng.choice(len(x), k, replace=False)
        return x[idx], y[idx]

    xi, yi = subsample(xi, img_te.label, n)
    xa, ya = subsample(xa, aud_te.label, n)

    p_ia = eqprop.predict(core, xi, src_is_img=True, mode=args.energy,
                          max_iters=args.max_iters, tol=args.tol, eta=args.eta)
    acc_img2aud = eqprop.retrieval_accuracy(p_ia, xa, ya, yi)

    p_ai = eqprop.predict(core, xa, src_is_img=False, mode=args.energy,
                          max_iters=args.max_iters, tol=args.tol, eta=args.eta)
    acc_aud2img = eqprop.retrieval_accuracy(p_ai, xi, yi, ya)
    return {"acc_img2aud": acc_img2aud, "acc_aud2img": acc_aud2img}


def main() -> int:
    args = parse_args()
    smoke = args.smoke
    steps = 5 if smoke else args.steps
    batch = 16 if smoke else args.batch
    eval_n = 64 if smoke else args.eval_n
    symmetric = not args.no_symmetric

    # --- data ------------------------------------------------------------
    img_tr, aud_tr = data.load_all("train")
    img_te, aud_te = data.load_all("test")
    data.assert_disjoint_speakers(aud_tr, aud_te)  # cheap guard against leaks
    means = prep.fit_prep(img_tr.embeddings, aud_tr.embeddings)

    # --- model -----------------------------------------------------------
    key = jax.random.PRNGKey(args.seed)
    core = eqprop.init_core(key, gain=args.init_gain, n_hidden=args.hidden,
                            hidden_act=args.hidden_act)
    optimizer = optax.adamw(
        learning_rate=args.lr, weight_decay=args.weight_decay
    )
    opt_state = optimizer.init(core)
    train_step, _ = eqprop.make_train_step(
        optimizer, algo=args.algo, symmetric=symmetric, beta=args.beta,
        bptt_steps=args.bptt_steps, mode=args.energy, max_iters=args.max_iters,
        tol=args.tol, eta=args.eta,
        min_eig=eig_floor(args.eig_floor, args.eta) if args.algo == "eqprop" else None,
    )

    run_config = {
        "steps": steps, "batch": batch, "seed": args.seed,
        "algo": args.algo, "symmetric": symmetric, "beta": args.beta,
        "eta": args.eta, "lr": args.lr, "weight_decay": args.weight_decay,
        "max_iters": args.max_iters, "tol": args.tol,
        "init_gain": args.init_gain,
        "eig_floor": eig_floor(args.eig_floor, args.eta) if args.algo == "eqprop" else None,
        "energy": args.energy, "bptt_steps": args.bptt_steps,
        "state_dim": eqprop.N + args.hidden, "hidden": args.hidden, "hidden_act": args.hidden_act,
        "embedding_dim": config.EMBEDDING_DIM,
        "pooling": config.POOLING, "audio_mask_padding": config.AUDIO_MASK_PADDING,
        "prep": "mean-centre + l2 (train stats)",
    }

    rng = np.random.default_rng(args.seed)
    last_loss = float("nan")
    eval_metrics: dict[str, float] = {}

    with tracking.Tracker(name=args.name or f"core_{args.algo}", group=args.group,
                          tags=args.tag, config_dict=run_config) as tr:
        for step in range(steps):
            x_img, x_aud, _labels = data.sample_pairs(img_tr, aud_tr, n=batch, rng=rng)
            xi = jnp.asarray(prep.apply_prep(x_img, means.image_mean))
            xa = jnp.asarray(prep.apply_prep(x_aud, means.audio_mean))
            core, opt_state, loss, _info = train_step(core, opt_state, xi, xa)
            last_loss = float(loss)

            metrics = {
                tracking.METRIC_STEP: step,
                tracking.METRIC_LOSS: last_loss,
            }
            if step % args.diag_every == 0 or step == steps - 1:
                # Convergence diagnostics reveal failure before the loss does.
                metrics.update(eqprop.diagnostics(
                    core, xi, xa, beta=args.beta, mode=args.energy,
                    max_iters=args.max_iters, tol=args.tol, eta=args.eta,
                ))
                metrics["spectral_radius"] = eqprop.spectral_radius(core)
            tr.log(metrics, step=step)

            if step % max(1, steps // 10) == 0 or step == steps - 1:
                print(f"step {step}/{steps} loss={last_loss:.4f} "
                      f"radius={eqprop.spectral_radius(core):.2f}")

            if args.eval_every and step > 0 and step % args.eval_every == 0:
                em = evaluate(core, img_te, aud_te, means, eval_n, args)
                tr.log(em, step=step)
                print(f"  eval@{step}: {em}")

        # --- final evaluation + durable record ---------------------------
        eval_metrics = {"n_steps": steps, "n_pairs_seen": steps * batch,
                        "final_loss": last_loss,
                        "spectral_radius": eqprop.spectral_radius(core)}
        if not args.no_eval:
            eval_metrics.update(evaluate(core, img_te, aud_te, means, eval_n, args))
        eval_metrics.update(eqprop.diagnostics(
            core, xi, xa, beta=args.beta, mode=args.energy,
            max_iters=args.max_iters, tol=args.tol, eta=args.eta,
        ))
        tr.log_summary(eval_metrics)
        print(f"done. {eval_metrics}")

    if not smoke:
        tracking.save_result(
            args.name or f"core_{args.algo}",
            {"metrics": eval_metrics, "config_overrides": run_config},
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
