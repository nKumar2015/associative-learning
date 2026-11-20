"""InfoNCE dual-encoder baseline (the proposal's standard contrastive baseline).

Two projection heads (image 768 -> d, audio 768 -> d, L2-normalised outputs)
are trained with a symmetric InfoNCE loss on label-matched pairs drawn by
`data.sample_pairs`. Inputs are prepped exactly like the linear baseline
(clean-train mean-centring + L2, `prep`).

Positives
---------
Pairs are label-mediated: the (image i, clip i) pair in a batch is an arbitrary
same-digit match, and ~B/10 other clips share its digit. Plain CLIP targets
(`positives="diag"`) would push those true matches apart, so the default
`positives="label"` spreads the target uniformly over every same-digit item in
the batch (multi-positive InfoNCE).

Decoding into the target's prepared space
-----------------------------------------
The harness scores (n, 768) vectors in the target modality's prepared space,
but InfoNCE produces a shared d-dim space. The default `decode="retrieval"`
does what a dual encoder does at use time: it encodes a fixed bank of clean
TRAIN items of the target modality, takes a softmax (at the learned
temperature) over the cue's similarity to the bank, and returns the weighted
average of the bank items' prepared 768-d vectors. It adds no trained
parameters and uses train data only. `decode="ridge"` instead fits a ridge map
from the target head's codes back to prepared vectors (an ablation).

Two variants, scored by the harness on identical cues (as in `linear`):

* `infonce_clean` (`fit_clean`): trained on clean train pairs.
* `infonce_degtrained` (`fit_degtrained`): trained on degraded TRAIN cues
  paired with clean same-digit targets of the other modality, both
  directions, mirroring `linear.fit_degtrained_maps`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .. import config, data, prep
from .linear import RIDGE_LAM, fit_ridge

POSITIVES = ("label", "diag")
DECODES = ("retrieval", "ridge")
TAU_MIN, TAU_MAX = 0.01, 1.0
EPS = 1e-8


@dataclass
class InfoNCEConfig:
    """Hyperparameters. Defaults are small enough for a 6 GB laptop GPU."""

    dim: int = 128           # shared embedding size
    hidden: int = 512        # hidden width of each head; 0 = linear head
    steps: int = 2000
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    tau_init: float = 0.07   # CLIP's initial temperature
    lr_schedule: str = "constant"  # or "cosine": 5% linear warmup, cosine decay to 0
    # infonce_degtrained: share of each batch drawn from clean train pairs (as the core's
    # --clean-frac); clean cues are otherwise ~4% of the degraded train cues.
    clean_frac: float = 0.0
    positives: str = "label"
    decode: str = "retrieval"
    bank_size: int = 10_000  # clean train items per modality for the decode
    # Same lambda as the linear baseline; much smaller overfits to the target head's codes.
    ridge_lam: float = RIDGE_LAM
    log_every: int = 100
    seed: int = 0

    def __post_init__(self) -> None:
        if self.positives not in POSITIVES:
            raise ValueError(f"positives must be one of {POSITIVES}, got {self.positives!r}")
        if self.decode not in DECODES:
            raise ValueError(f"decode must be one of {DECODES}, got {self.decode!r}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be constant or cosine, got {self.lr_schedule!r}")
        if not 0.0 <= self.clean_frac < 1.0:
            raise ValueError(f"clean_frac must be in [0, 1), got {self.clean_frac}")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Heads and loss (pure JAX)
# --------------------------------------------------------------------------
def init_head(key: jax.Array, d_in: int, hidden: int, d_out: int) -> dict:
    """He-init MLP (one GELU hidden layer), or a single linear layer if hidden == 0."""
    if hidden == 0:
        return {"W": jax.random.normal(key, (d_in, d_out)) / jnp.sqrt(d_in)}
    k1, k2 = jax.random.split(key)
    return {
        "W1": jax.random.normal(k1, (d_in, hidden)) * jnp.sqrt(2.0 / d_in),
        "b1": jnp.zeros(hidden),
        "W2": jax.random.normal(k2, (hidden, d_out)) / jnp.sqrt(hidden),
        "b2": jnp.zeros(d_out),
    }


def apply_head(params: dict, x: jax.Array) -> jax.Array:
    """Project and L2-normalise each row."""
    if "W" in params:
        z = x @ params["W"]
    else:
        z = jax.nn.gelu(x @ params["W1"] + params["b1"]) @ params["W2"] + params["b2"]
    return z / jnp.maximum(jnp.linalg.norm(z, axis=-1, keepdims=True), EPS)


def init_params(key: jax.Array, cfg: InfoNCEConfig, d_in: int = config.EMBEDDING_DIM) -> dict:
    ki, ka = jax.random.split(key)
    return {
        "image": init_head(ki, d_in, cfg.hidden, cfg.dim),
        "audio": init_head(ka, d_in, cfg.hidden, cfg.dim),
        # Explicit dtype: a weakly-typed scalar turns strong after one update,
        # which changes the step's input types and forces a second ~20 s compile.
        "log_tau": jnp.asarray(np.log(cfg.tau_init), dtype=jnp.float32),
    }


def temperature(log_tau: jax.Array) -> jax.Array:
    return jnp.clip(jnp.exp(log_tau), TAU_MIN, TAU_MAX)


def _tau_value(log_tau) -> float:
    """Host-side `temperature` (avoids compiling tiny eager ops; ~1 s each on GPU)."""
    return float(np.clip(np.exp(float(log_tau)), TAU_MIN, TAU_MAX))


# Jitted once per shape; eager JAX would compile every op inside separately.
_apply_head_jit = jax.jit(apply_head)


def infonce_loss(
    zi: jax.Array, za: jax.Array, labels: jax.Array, log_tau: jax.Array, positives: str,
) -> jax.Array:
    """Symmetric InfoNCE between unit-norm codes zi, za (B, d).

    `positives="label"`: every same-digit pair in the batch is a positive, with
    the target spread uniformly over them. `"diag"`: only (i, i), as in CLIP.
    """
    logits = zi @ za.T / temperature(log_tau)
    if positives == "label":
        target = (labels[:, None] == labels[None, :]).astype(logits.dtype)
        target = target / target.sum(axis=1, keepdims=True)
    else:
        target = jnp.eye(len(labels), dtype=logits.dtype)
    # `target` is symmetric in both modes, so it serves both directions.
    i2a = -(target * jax.nn.log_softmax(logits, axis=1)).sum(axis=1).mean()
    a2i = -(target * jax.nn.log_softmax(logits.T, axis=1)).sum(axis=1).mean()
    return 0.5 * (i2a + a2i)


# --------------------------------------------------------------------------
# Harness method
# --------------------------------------------------------------------------
@dataclass
class InfoNCEModel:
    """Harness method: raw embedding of one modality -> prepared other modality."""

    params: dict
    mu_image: np.ndarray
    mu_audio: np.ndarray
    # Clean TRAIN items in prepared space, and their codes, for the decode.
    bank_image: np.ndarray
    bank_audio: np.ndarray
    code_image: np.ndarray
    code_audio: np.ndarray
    tau: float
    decode: str = "retrieval"
    # Ridge decode only: code -> prepared vector, per target modality.
    dec_image: np.ndarray | None = None
    dec_audio: np.ndarray | None = None
    history: list[dict] = field(default_factory=list)

    def encode(self, modality: str, raw: np.ndarray) -> np.ndarray:
        mu = self.mu_image if modality == "image" else self.mu_audio
        x = prep.apply_prep(np.asarray(raw, dtype=np.float32), mu.astype(np.float32))
        return np.asarray(_apply_head_jit(self.params[modality], jnp.asarray(x)))

    def _decode(self, z: np.ndarray, target: str) -> np.ndarray:
        if self.decode == "ridge":
            dec = self.dec_image if target == "image" else self.dec_audio
            return z.astype(np.float64) @ dec
        bank = self.bank_image if target == "image" else self.bank_audio
        codes = self.code_image if target == "image" else self.code_audio
        logits = (z.astype(np.float64) @ codes.T.astype(np.float64)) / self.tau
        w = np.exp(logits - logits.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        return w @ bank.astype(np.float64)

    def predict_i2a(self, raw_image: np.ndarray) -> np.ndarray:
        return self._decode(self.encode("image", raw_image), "audio")

    def predict_a2i(self, raw_audio: np.ndarray) -> np.ndarray:
        return self._decode(self.encode("audio", raw_audio), "image")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _as_embeddings(x: np.ndarray, y: np.ndarray) -> data.Embeddings:
    """Wrap prepped arrays so pairs are drawn by the shared `data.sample_pairs`."""
    return data.Embeddings(embeddings=x, label=np.asarray(y, dtype=np.int32),
                           key=np.arange(len(y)))


def _stratified(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Label-balanced subsample of size n (all rows if n >= len)."""
    if n >= len(y):
        return np.arange(len(y))
    per, extra = divmod(n, config.NUM_DIGITS)
    parts = [
        rng.choice(np.flatnonzero(y == d), per + (d < extra), replace=False)
        for d in range(config.NUM_DIGITS)
    ]
    return np.sort(np.concatenate(parts))


def _train(
    streams: list[tuple[data.Embeddings, data.Embeddings]],
    cfg: InfoNCEConfig,
    tracker=None,
    tag: str = "",
    clean: tuple[data.Embeddings, data.Embeddings] | None = None,
) -> tuple[dict, list[dict]]:
    """Adam(W) on the mean InfoNCE loss over one batch per (image, audio) stream.

    With `clean` and `cfg.clean_frac` > 0, that share of every stream's batch is
    replaced by clean (image, audio) pairs.
    """
    rng = np.random.default_rng(cfg.seed)
    params = jax.jit(lambda k: init_params(k, cfg))(jax.random.PRNGKey(cfg.seed))
    # No weight decay on the temperature.
    mask = jax.tree.map(lambda _: True, params)
    mask["log_tau"] = False
    lr = cfg.lr
    if cfg.lr_schedule == "cosine":
        lr = optax.warmup_cosine_decay_schedule(
            0.0, cfg.lr, warmup_steps=max(1, cfg.steps // 20), decay_steps=cfg.steps)
    opt = optax.adamw(lr, weight_decay=cfg.weight_decay, mask=mask)
    n_clean = int(round(cfg.clean_frac * cfg.batch)) if clean is not None else 0
    opt_state = jax.jit(opt.init)(params)
    positives = cfg.positives

    def loss_fn(p, xi, xa, lab):
        def one(a, b, ll):
            return infonce_loss(apply_head(p["image"], a), apply_head(p["audio"], b),
                                ll, p["log_tau"], positives)
        return jax.vmap(one)(xi, xa, lab).mean()

    @jax.jit
    def step(p, s, xi, xa, lab):
        loss, g = jax.value_and_grad(loss_fn)(p, xi, xa, lab)
        updates, s = opt.update(g, s, p)
        return optax.apply_updates(p, updates), s, loss

    history: list[dict] = []
    for t in range(1, cfg.steps + 1):
        batches = [data.sample_pairs(img, aud, cfg.batch - n_clean, rng) for img, aud in streams]
        if n_clean:
            batches = [tuple(np.concatenate([u, v]) for u, v in
                             zip(b, data.sample_pairs(*clean, n_clean, rng), strict=True))
                       for b in batches]
        xi = jnp.asarray(np.stack([b[0] for b in batches]), dtype=jnp.float32)
        xa = jnp.asarray(np.stack([b[1] for b in batches]), dtype=jnp.float32)
        lab = jnp.asarray(np.stack([b[2] for b in batches]))
        params, opt_state, loss = step(params, opt_state, xi, xa, lab)
        if t % cfg.log_every == 0 or t == cfg.steps:
            rec = {"step": t, "loss": float(loss), "tau": _tau_value(params["log_tau"])}
            history.append(rec)
            if tracker is not None:
                tracker.log({f"{tag}loss": rec["loss"], f"{tag}tau": rec["tau"]}, step=t)
    return params, history


def _finish(
    params: dict,
    history: list[dict],
    p: prep.Prep,
    Xi_n: np.ndarray, yi: np.ndarray,
    Ya_n: np.ndarray, ya: np.ndarray,
    cfg: InfoNCEConfig,
) -> InfoNCEModel:
    """Build the decode bank (clean TRAIN items) and wrap the trained heads."""
    rng = np.random.default_rng(cfg.seed + 1)
    bank_i = Xi_n[_stratified(yi, cfg.bank_size, rng)]
    bank_a = Ya_n[_stratified(ya, cfg.bank_size, rng)]
    code_i = np.asarray(_apply_head_jit(params["image"], jnp.asarray(bank_i)))
    code_a = np.asarray(_apply_head_jit(params["audio"], jnp.asarray(bank_a)))
    model = InfoNCEModel(
        params=params,
        mu_image=p.image_mean,
        mu_audio=p.audio_mean,
        bank_image=bank_i,
        bank_audio=bank_a,
        code_image=code_i,
        code_audio=code_a,
        tau=_tau_value(params["log_tau"]),
        decode=cfg.decode,
        history=history,
    )
    if cfg.decode == "ridge":
        model.dec_image = fit_ridge(code_i.astype(np.float64), bank_i.astype(np.float64),
                                    cfg.ridge_lam)
        model.dec_audio = fit_ridge(code_a.astype(np.float64), bank_a.astype(np.float64),
                                    cfg.ridge_lam)
    return model


def _prepped(Xi: np.ndarray, Ya: np.ndarray) -> tuple[prep.Prep, np.ndarray, np.ndarray]:
    p = prep.fit_prep(Xi, Ya)
    return (p,
            prep.apply_prep(np.asarray(Xi, dtype=np.float32), p.image_mean.astype(np.float32)),
            prep.apply_prep(np.asarray(Ya, dtype=np.float32), p.audio_mean.astype(np.float32)))


def fit_clean(
    Xi: np.ndarray, yi: np.ndarray, Ya: np.ndarray, ya: np.ndarray,
    cfg: InfoNCEConfig | None = None, tracker=None,
) -> InfoNCEModel:
    """Train on clean, label-matched TRAIN pairs (`infonce_clean`)."""
    cfg = cfg or InfoNCEConfig()
    p, Xi_n, Ya_n = _prepped(Xi, Ya)
    stream = (_as_embeddings(Xi_n, yi), _as_embeddings(Ya_n, ya))
    params, hist = _train([stream], cfg, tracker, tag="infonce_clean/")
    return _finish(params, hist, p, Xi_n, yi, Ya_n, ya, cfg)


def fit_degtrained(
    Xi_deg: np.ndarray, yi_deg: np.ndarray, Ya_deg: np.ndarray, ya_deg: np.ndarray,
    Xi: np.ndarray, yi: np.ndarray, Ya: np.ndarray, ya: np.ndarray,
    cfg: InfoNCEConfig | None = None, tracker=None,
) -> InfoNCEModel:
    """Train on degraded TRAIN cues paired with clean targets (`infonce_degtrained`).

    `X*_deg` are raw degraded TRAIN embeddings (e.g. `harness.build_train_cues`),
    prepped with the CLEAN train means as test cues are. Each step uses two
    batches: (degraded image, clean audio) and (clean image, degraded audio).
    """
    cfg = cfg or InfoNCEConfig()
    p, Xi_n, Ya_n = _prepped(Xi, Ya)
    Xi_deg_n = prep.apply_prep(np.asarray(Xi_deg, dtype=np.float32),
                               p.image_mean.astype(np.float32))
    Ya_deg_n = prep.apply_prep(np.asarray(Ya_deg, dtype=np.float32),
                               p.audio_mean.astype(np.float32))
    streams = [
        (_as_embeddings(Xi_deg_n, yi_deg), _as_embeddings(Ya_n, ya)),
        (_as_embeddings(Xi_n, yi), _as_embeddings(Ya_deg_n, ya_deg)),
    ]
    params, hist = _train(streams, cfg, tracker, tag="infonce_degtrained/",
                          clean=(_as_embeddings(Xi_n, yi), _as_embeddings(Ya_n, ya)))
    return _finish(params, hist, p, Xi_n, yi, Ya_n, ya, cfg)
