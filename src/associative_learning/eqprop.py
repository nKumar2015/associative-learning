"""Symmetric recurrent core trained with Equilibrium Propagation.

The core is a continuous Hopfield-like energy model over a joint 1536-d state
`s = [image_rep | audio_rep]` (plus optional free hidden units appended after
the two blocks, `init_core(n_hidden=...)`), parameterised by a symmetric weight matrix `W`
and bias `b`. It is trained to recover one modality from the other: clamp the
source block, relax to a free-phase fixed point, nudge the target block toward
the true target, and use the difference of the two fixed points as the gradient
(Scellier & Bengio). See `research.md` Task A and `TODO.md` section 8.

Because the proposal's equations are embedded as images in `research.md`, this
implements the canonical formulation its prose describes:

    a = rho(s) = tanh(s)                    (bounded => energy bounded below)
    E = 0.5||s||^2 - 0.5 a'W a - b'a        (W symmetric)
    free:    ds = -s + rho'(s) * (W a + b)
    nudged:  ds = -s + rho'(s) * (W a + b - beta * out_mask * (a - target))

The gradient estimator is the symmetric central difference

    dW ~= (1/(2 beta)) * sym(a_- a_-^T - a_+ a_+^T)
    db ~= (1/(2 beta)) * (a_- - a_+)

using the local Hebbian co-activation of the two nudged equilibria. Its sign
and correctness are fixed by comparison with autodiff in `tests/test_eqprop.py`
rather than trusted on the strength of the derivation.

Design notes
------------
* **State is encoder-agnostic.** The core only ever sees `embedding_A` and
  `embedding_B`, so swapping ViT/AST is a config change (TODO.md section 8).
* **Mean-centre + L2-normalise first** (`prep.py`); the two frozen spaces have
  different anisotropy cones and are not comparable raw.
* **`W` is always symmetrised** where used, so it stays symmetric for all time
  under a symmetric initialisation and a gradient that is itself symmetric.
* **Symmetric nudging** (+beta and -beta) is the default: plain nudging carries
  an O(beta) bias that symmetric nudging cancels to O(beta^2).
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import config

D = config.EMBEDDING_DIM           # one modality, 768
N = 2 * D                          # joint state, 1536


# --------------------------------------------------------------------------
# Parameters and energy
# --------------------------------------------------------------------------
class SymmetricCore(eqx.Module):
    """Symmetric `W` (n, n) and bias `b` (n,) over the joint state.

    The last `n_hidden` units are hidden (static, so it is part of the tree
    structure). `hidden_act` is their activation: `hardsig` (`clip(s, 0, 1)`,
    with the hidden state projected onto [0, 1] every step) or `tanh`. The
    modality units always use the `mode` activation passed to each call.
    """

    W: jax.Array
    b: jax.Array
    n_hidden: int = eqx.field(static=True, default=0)
    hidden_act: str = eqx.field(static=True, default="tanh")

    def with_params(self, W: jax.Array, b: jax.Array) -> SymmetricCore:
        """Same layout (hidden size and activation), new parameters."""
        return SymmetricCore(W, b, self.n_hidden, self.hidden_act)

    def synced(self) -> SymmetricCore:
        """Return a copy with an exactly symmetric `W` (0.5 (W + Wᵀ))."""
        return self.with_params(0.5 * (self.W + self.W.T), self.b)

    def act(self, s: jax.Array, mode: str = "tanh") -> jax.Array:
        """Per-unit activation: `mode` on modality units, `hidden_act` on hidden."""
        return _per_unit(s, self.n_hidden, lambda v: activation(v, mode),
                         lambda h: activation(h, self.hidden_act))

    def act_grad(self, s: jax.Array, mode: str = "tanh") -> jax.Array:
        return _per_unit(s, self.n_hidden, lambda v: activation_grad(v, mode),
                         lambda h: activation_grad(h, self.hidden_act))

    def project(self, s: jax.Array) -> jax.Array:
        """Keep hard-sigmoid hidden states in [0, 1] (projected dynamics).

        Without the projection a unit pushed below 0 has zero slope there and
        decays towards 0 without ever crossing back: it would be dead.
        """
        if self.n_hidden == 0 or self.hidden_act != "hardsig":
            return s
        return _per_unit(s, self.n_hidden, lambda v: v, lambda h: jnp.clip(h, 0.0, 1.0))

    def energy(self, s: jax.Array, mode: str = "tanh") -> jax.Array:
        """Scalar energy. `mode` selects the modality activation (tanh|quadratic)."""
        a = self.act(s, mode)
        W = 0.5 * (self.W + self.W.T)
        return 0.5 * jnp.sum(s * s) - 0.5 * (a @ W @ a) - self.b @ a


def _per_unit(s: jax.Array, n_hidden: int, visible, hidden) -> jax.Array:
    if n_hidden == 0:
        return visible(s)
    return jnp.concatenate([visible(s[:-n_hidden]), hidden(s[-n_hidden:])])


def activation(s: jax.Array, mode: str = "tanh") -> jax.Array:
    """Activation. `quadratic` (identity) is the linear ablation; `hardsig` is
    `clip(s, 0, 1)` — kinked at 0, so nonlinear at any input scale (tanh is
    ~linear for the small values this core sees)."""
    if mode == "quadratic":
        return s
    if mode == "hardsig":
        return jnp.clip(s, 0.0, 1.0)
    return jnp.tanh(s)


def activation_grad(s: jax.Array, mode: str = "tanh") -> jax.Array:
    if mode == "quadratic":
        return jnp.ones_like(s)
    if mode == "hardsig":
        # Closed interval: a unit sitting at 0 (after projection) can switch on.
        return ((s >= 0.0) & (s <= 1.0)).astype(s.dtype)
    return 1.0 - jnp.tanh(s) ** 2


def init_core(
    key: jax.Array, gain: float | None = None, n_hidden: int = 0,
    hidden_act: str = "hardsig",
) -> SymmetricCore:
    """Contractive symmetric init over `N + n_hidden` units.

    `W ~ N(0, (gain/sqrt(n))^2)`, symmetrised, so the spectral radius is about
    `2*gain` (0.3 => ~0.6) and relaxation is stable for `eta < 2`. The
    cross-modal blocks are kept nonzero so the free phase already predicts the
    unclamped modality rather than starting from an all-zero block.

    `n_hidden` appends hidden units after the two modality blocks. They are
    never clamped and never nudged, so they are free to saturate. Without them
    the cue is clamped and the output is the only nonlinearity, and under MSE
    the output stays small, i.e. in tanh's linear range: the core is then an
    (affine) linear map. Tanh hidden units stay in that range too (measured:
    |a| <= 0.03), hence the `hardsig` default.
    """
    gain = config.CORE_INIT_GAIN if gain is None else gain
    n = N + n_hidden
    w = jax.random.normal(key, (n, n)) * (gain / jnp.sqrt(n))
    return SymmetricCore(W=0.5 * (w + w.T), b=jnp.zeros(n), n_hidden=n_hidden,
                         hidden_act=hidden_act if n_hidden else "tanh")


def hidden_size(core: SymmetricCore, d: int) -> int:
    """Number of hidden units in `core` (static); checked against `d`."""
    if core.b.shape[0] != 2 * d + core.n_hidden:
        raise ValueError(f"core has {core.b.shape[0]} units, expected 2*{d} + "
                         f"{core.n_hidden} hidden")
    return core.n_hidden


# --------------------------------------------------------------------------
# Relaxation to equilibrium
# --------------------------------------------------------------------------
class SolveResult(NamedTuple):
    s: jax.Array          # (N,) fixed point
    iters: jax.Array      # scalar int32
    diverged: jax.Array   # scalar bool (hit the iteration cap)
    energy: jax.Array     # scalar energy at the returned state


def euler_step(
    core: SymmetricCore,
    s: jax.Array,
    clamp: jax.Array,
    clamp_value: jax.Array,
    eta: float = config.CORE_ETA,
    beta: jax.Array = 0.0,
    out_mask: jax.Array | None = None,
    target: jax.Array | None = None,
    mode: str = "tanh",
) -> jax.Array:
    """One Forward-Euler step of `ds = -s + rho'(s)(W a + b - beta * nudge)`.

    Clamped positions are reset to `clamp_value` after the update.
    """
    W = 0.5 * (core.W + core.W.T)
    out_mask = jnp.zeros_like(s) if out_mask is None else out_mask
    target = jnp.zeros_like(s) if target is None else target
    beta = jnp.asarray(beta, s.dtype)
    a = core.act(s, mode)
    force = W @ a + core.b - beta * out_mask * (a - target)
    s = core.project(s + eta * (-s + core.act_grad(s, mode) * force))
    return jnp.where(clamp, clamp_value, s)


def relax(
    core: SymmetricCore,
    s0: jax.Array,
    clamp: jax.Array,
    beta: jax.Array = 0.0,
    out_mask: jax.Array | None = None,
    target: jax.Array | None = None,
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
    mode: str = "tanh",
) -> SolveResult:
    """Integrate the dynamics to a fixed point with `lax.while_loop`.

    Positions where `clamp` is True are hard-clamped to `s0` every step; when
    `beta != 0`, `out_mask` selects output units and `target` is the desired
    final activation there. `prev` is seeded at +inf so the first condition is
    always true (otherwise `s0` would compare equal to itself and exit at once).
    The iteration cap makes a non-converging batch return its last state instead
    of hanging.
    """

    def step(s: jax.Array) -> jax.Array:
        return euler_step(core, s, clamp, s0, eta, beta, out_mask, target, mode)

    def cond(carry) -> jax.Array:
        s, i, prev = carry
        return (i < max_iters) & (jnp.max(jnp.abs(s - prev)) > tol)

    def body(carry):
        s, i, _prev = carry
        return (step(s), i + 1, s)

    seed = jnp.full_like(s0, jnp.inf)
    s, iters, _ = jax.lax.while_loop(cond, body, (s0, jnp.asarray(0, jnp.int32), seed))
    return SolveResult(
        s=s,
        iters=iters,
        diverged=iters >= max_iters,
        energy=core.energy(s, mode),
    )


# --------------------------------------------------------------------------
# Direction setup
# --------------------------------------------------------------------------
def direction(
    source: jax.Array, target: jax.Array, src_is_img: jax.Array, n_hidden: int = 0
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build (s0, clamp, out_mask, target_state) for one direction.

    `source`/`target` are (d,) prepared embeddings; the source block is clamped
    and the target block is the free output. The modality width `d` is inferred
    from the inputs (so the core can be exercised at a small test dimension);
    all four returned arrays are (2d + n_hidden,). Hidden units start at zero,
    are free, and carry no target.
    """
    source = jnp.asarray(source).reshape(-1)
    target = jnp.asarray(target).reshape(-1)
    d = source.shape[0]
    img = jnp.asarray(src_is_img)

    s0 = jnp.where(
        img,
        jnp.concatenate([source, jnp.zeros(d)]),
        jnp.concatenate([jnp.zeros(d), source]),
    )
    clamp = jnp.where(
        img,
        jnp.concatenate([jnp.ones(d, bool), jnp.zeros(d, bool)]),
        jnp.concatenate([jnp.zeros(d, bool), jnp.ones(d, bool)]),
    ).astype(bool)
    out_mask = jnp.where(
        img,
        jnp.concatenate([jnp.zeros(d), jnp.ones(d)]),
        jnp.concatenate([jnp.ones(d), jnp.zeros(d)]),
    )
    tgt_state = jnp.where(
        img,
        jnp.concatenate([source, target]),
        jnp.concatenate([target, source]),
    )
    if n_hidden:
        zeros = jnp.zeros(n_hidden, s0.dtype)
        s0 = jnp.concatenate([s0, zeros])
        clamp = jnp.concatenate([clamp, jnp.zeros(n_hidden, bool)])
        out_mask = jnp.concatenate([out_mask, jnp.zeros(n_hidden, out_mask.dtype)])
        tgt_state = jnp.concatenate([tgt_state, jnp.zeros(n_hidden, tgt_state.dtype)])
    return s0, clamp, out_mask, tgt_state


def core_direction(
    core: SymmetricCore, source: jax.Array, target: jax.Array, src_is_img: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`direction` sized to `core` (adds its hidden units, if any)."""
    d = jnp.size(source)
    return direction(source, target, src_is_img, hidden_size(core, d))


def output_block(s: jax.Array, d: int, src_is_img: bool) -> jax.Array:
    """The predicted modality's (d,) block of a state (python-bool direction)."""
    return s[d:2 * d] if src_is_img else s[:d]


class FreeInfo(NamedTuple):
    """Free-phase diagnostics carried out of the custom VJP forward pass."""

    s_free: jax.Array
    iters_free: jax.Array
    energy_free: jax.Array
    diverged_free: jax.Array


def free_value(
    core: SymmetricCore,
    source: jax.Array,
    target: jax.Array,
    src_is_img: jax.Array,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> tuple[jax.Array, FreeInfo]:
    """Free-phase reconstruction loss and diagnostics (no nudge)."""
    s0, clamp, out_mask, tgt_state = core_direction(core, source, target, src_is_img)
    r = relax(core, s0, clamp, beta=0.0, max_iters=max_iters, tol=tol,
              eta=eta, mode=mode)
    residual = out_mask * (core.act(r.s, mode) - tgt_state)
    loss = 0.5 * jnp.sum(residual ** 2)
    info = FreeInfo(r.s, r.iters.astype(jnp.float32), r.energy,
                    r.diverged.astype(jnp.float32))
    return loss, info


def nudged_fixed_point(
    core: SymmetricCore,
    source: jax.Array,
    target: jax.Array,
    src_is_img: jax.Array,
    beta: float,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> SolveResult:
    s0, clamp, out_mask, tgt_state = core_direction(core, source, target, src_is_img)
    return relax(core, s0, clamp, beta=beta, out_mask=out_mask, target=tgt_state,
                 max_iters=max_iters, tol=tol, eta=eta, mode=mode)


def _eqprop_grads(
    core: SymmetricCore, s_plus: jax.Array, s_minus: jax.Array, beta: float, mode: str
) -> SymmetricCore:
    """Symmetric central-difference estimator for `(W, b)`.

    With `E = 0.5||s||^2 - 0.5 a'W a - b'a` and `E_total = E + beta*C`, the
    IFT gradient is `dC/dtheta ~= (1/2beta)[dE/dtheta(s_+) - dE/dtheta(s_-)]`.
    Since `dE/dW = -0.5 a a^T` (the 0.5 from the quadratic form), the weights
    carry an extra factor of 2 — hence the `1/(4 beta)`. Verified against
    autodiff, which is what fixes the constants and sign here.
    """
    a_p, a_m = core.act(s_plus, mode), core.act(s_minus, mode)
    dW = (a_m[:, None] * a_m[None, :] - a_p[:, None] * a_p[None, :]) / (4.0 * beta)
    return core.with_params(0.5 * (dW + dW.T), (a_m - a_p) / (2.0 * beta))


def _plain_grads(
    core: SymmetricCore, s_free: jax.Array, s_plus: jax.Array, beta: float, mode: str
) -> SymmetricCore:
    """One-sided (plain) nudge estimator, for the symmetric-vs-plain ablation.

    Carries the O(beta) bias symmetric nudging cancels. `dC/dtheta ~=
    (1/beta)[dE/dtheta(s_+) - dE/dtheta(s_0)]`, again with the 0.5 from the
    quadratic energy — hence `1/(2 beta)`.
    """
    a_f, a_p = core.act(s_free, mode), core.act(s_plus, mode)
    dW = (a_f[:, None] * a_f[None, :] - a_p[:, None] * a_p[None, :]) / (2.0 * beta)
    return core.with_params(0.5 * (dW + dW.T), (a_f - a_p) / beta)


def pair_grads(
    core: SymmetricCore,
    x_img: jax.Array,
    x_aud: jax.Array,
    symmetric: bool = True,
    beta: float = config.CORE_BETA,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> SymmetricCore:
    """EqProp estimator for one pair — both directions summed (no autodiff)."""
    g_ia = direction_grads(core, x_img, x_aud, True, symmetric, beta, mode,
                           max_iters, tol, eta)
    g_ai = direction_grads(core, x_aud, x_img, False, symmetric, beta, mode,
                           max_iters, tol, eta)
    return jax.tree.map(jnp.add, g_ia, g_ai)


def direction_grads(
    core: SymmetricCore,
    source: jax.Array,
    target: jax.Array,
    src_is_img: bool,
    symmetric: bool = True,
    beta: float = config.CORE_BETA,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> SymmetricCore:
    """EqProp estimator for one direction: clamp `source`, nudge toward `target`."""
    img = jnp.asarray(src_is_img)
    plus = nudged_fixed_point(core, source, target, img, beta, mode,
                              max_iters, tol, eta)
    if symmetric:
        minus = nudged_fixed_point(core, source, target, img, -beta, mode,
                                   max_iters, tol, eta)
        return _eqprop_grads(core, plus.s, minus.s, beta, mode)
    s0, clamp, _, _ = core_direction(core, source, target, img)
    free = relax(core, s0, clamp, beta=0.0, max_iters=max_iters,
                 tol=tol, eta=eta, mode=mode)
    return _plain_grads(core, free.s, plus.s, beta, mode)


# --------------------------------------------------------------------------
# EqProp loss as a batch-level custom VJP
# --------------------------------------------------------------------------
def make_eqprop_loss(
    mode: str = "tanh",
    symmetric: bool = True,
    beta: float = config.CORE_BETA,
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
):
    """Build `(core, x_img, x_aud) -> (mean_loss, info)` via `jax.custom_vjp`.

    Forward runs only the free phase; the nudged phases run in the backward
    pass, so no relaxation trajectory is stored. The VJP is defined at the
    batch level, with the per-example solves inside `vmap` (outside any
    differentiation), which avoids relying on vmap-through-custom_vjp support.

    Each pair trains both directions (img->aud and aud->img). This is the
    special case of `make_directional_eqprop_loss` with the same pairs in both.
    """
    directional = make_directional_eqprop_loss(mode, symmetric, beta, max_iters, tol, eta)

    def batch_loss(core, x_img, x_aud):
        return directional(core, x_img, x_aud, x_aud, x_img)

    return batch_loss


def make_directional_eqprop_loss(
    mode: str = "tanh",
    symmetric: bool = True,
    beta: float = config.CORE_BETA,
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
):
    """Build `(core, src_ia, tgt_ia, src_ai, tgt_ai) -> (mean_loss, info)`.

    img->aud trains on the `(src_ia, tgt_ia)` pairs and aud->img on the
    `(src_ai, tgt_ai)` pairs; the per-example loss is the sum of the two. Used
    for degradation training, where a (degraded image, clean audio) pair must
    train img->aud only: run aud->img it would teach the core to reconstruct
    the degraded image. All four arrays share the batch size.
    """

    def per_example(core, src_ia, tgt_ia, src_ai, tgt_ai):
        l_ia, i_ia = free_value(core, src_ia, tgt_ia, jnp.asarray(True), mode,
                                max_iters, tol, eta)
        l_ai, i_ai = free_value(core, src_ai, tgt_ai, jnp.asarray(False), mode,
                                max_iters, tol, eta)
        info = FreeInfo(
            s_free=i_ia.s_free,  # one representative state for diagnostics
            iters_free=jnp.stack([i_ia.iters_free, i_ai.iters_free]),
            energy_free=jnp.stack([i_ia.energy_free, i_ai.energy_free]),
            diverged_free=jnp.stack([i_ia.diverged_free, i_ai.diverged_free]),
        )
        return l_ia + l_ai, info

    def batch(core, *xs):
        per, info = jax.vmap(per_example, in_axes=(None, 0, 0, 0, 0))(core, *xs)
        return jnp.mean(per), info

    @jax.custom_vjp
    def batch_loss(core, src_ia, tgt_ia, src_ai, tgt_ai):
        return batch(core, src_ia, tgt_ia, src_ai, tgt_ai)

    def fwd(core, src_ia, tgt_ia, src_ai, tgt_ai):
        value, info = batch(core, src_ia, tgt_ia, src_ai, tgt_ai)
        return (value, info), (core, src_ia, tgt_ia, src_ai, tgt_ai)

    def example_grads(core, src_ia, tgt_ia, src_ai, tgt_ai):
        g_ia = direction_grads(core, src_ia, tgt_ia, True, symmetric, beta, mode,
                               max_iters, tol, eta)
        g_ai = direction_grads(core, src_ai, tgt_ai, False, symmetric, beta, mode,
                               max_iters, tol, eta)
        return jax.tree.map(jnp.add, g_ia, g_ai)

    def bwd(res, cotangent):
        core, *xs = res
        dloss, _dinfo = cotangent
        per = jax.vmap(example_grads, in_axes=(None, 0, 0, 0, 0))(core, *xs)
        dcore = jax.tree.map(lambda x: jnp.mean(x, axis=0) * dloss, per)
        return (dcore, None, None, None, None)

    batch_loss.defvjp(fwd, bwd)
    return batch_loss


# --------------------------------------------------------------------------
# Truncated-BPTT fallback (exact gradients, O(K) memory)
# --------------------------------------------------------------------------
def make_bptt_loss(
    steps: int = 40,
    mode: str = "tanh",
    eta: float = config.CORE_ETA,
):
    """Build `(core, x_img, x_aud) -> (mean_loss, info)` with unrolled autodiff."""

    def per_example(core, x_img, x_aud):
        total = 0.0
        for source, target, img in ((x_img, x_aud, True), (x_aud, x_img, False)):
            s0, clamp, out_mask, tgt_state = core_direction(
                core, source, target, jnp.asarray(img))
            def body(s, _, s0=s0, clamp=clamp):
                return euler_step(core, s, clamp, s0, eta, mode=mode), None

            s, _ = jax.lax.scan(body, s0, None, length=steps)
            residual = out_mask * (core.act(s, mode) - tgt_state)
            total = total + 0.5 * jnp.sum(residual ** 2)
        info = FreeInfo(
            s_free=s,
            iters_free=jnp.stack([jnp.asarray(steps, jnp.float32)] * 2),
            energy_free=jnp.stack([core.energy(s, mode)] * 2),
            diverged_free=jnp.zeros(2, jnp.float32),
        )
        return total, info

    @jax.jit
    def batch_loss(core, x_img, x_aud):
        per, info = jax.vmap(per_example, in_axes=(None, 0, 0))(core, x_img, x_aud)
        return jnp.mean(per), info

    return batch_loss


# --------------------------------------------------------------------------
# Train step
# --------------------------------------------------------------------------
def make_train_step(
    optimizer,
    algo: str = "eqprop",
    symmetric: bool = True,
    beta: float = config.CORE_BETA,
    bptt_steps: int = 40,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
    directional: bool = False,
    min_eig: float | None = None,
):
    """Jitted train step. `algo` is `eqprop` (custom VJP) or `bptt` (unrolled).

    `train_step(core, opt_state, x_img, x_aud)` trains both directions on each
    pair. With `directional=True` (EqProp only) it is
    `train_step(core, opt_state, src_ia, tgt_ia, src_ai, tgt_ai)`; see
    `make_directional_eqprop_loss`. `min_eig` (e.g. `auto_eig_floor(eta)`)
    projects `W`'s spectrum after every update; None leaves it unconstrained.
    """
    if algo == "bptt":
        if directional:
            raise ValueError("directional training is implemented for algo='eqprop' only")
        batch_loss = make_bptt_loss(bptt_steps, mode, eta)
    elif directional:
        batch_loss = make_directional_eqprop_loss(mode, symmetric, beta, max_iters, tol, eta)
    else:
        batch_loss = make_eqprop_loss(mode, symmetric, beta, max_iters, tol, eta)

    @jax.jit
    def train_step(core, opt_state, *batch):
        (loss, info), grads = jax.value_and_grad(batch_loss, has_aux=True)(
            core, *batch
        )
        updates, opt_state = optimizer.update(grads, opt_state, core)
        core = eqx.apply_updates(core, updates).synced()
        if min_eig is not None:
            core = clip_spectrum(core, min_eig)
        return core, opt_state, loss, info

    return train_step, batch_loss


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def diagnostics(
    core: SymmetricCore,
    x_img: jax.Array,
    x_aud: jax.Array,
    beta: float = config.CORE_BETA,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> dict[str, float]:
    """EqProp-specific metrics that reveal failure before the loss does.

    Runs a free and both nudged solves (no differentiation), so it is a
    separate pass from training and can be called every N steps.
    """

    def per_example(core, x_img, x_aud):
        out = []
        for source, target, img in ((x_img, x_aud, True), (x_aud, x_img, False)):
            img = jnp.asarray(img)
            free = nudged_fixed_point(core, source, target, img, 0.0, mode,
                                      max_iters, tol, eta)
            plus = nudged_fixed_point(core, source, target, img, beta, mode,
                                      max_iters, tol, eta)
            out.append(jnp.stack([
                free.iters.astype(jnp.float32),
                plus.iters.astype(jnp.float32),
                free.diverged.astype(jnp.float32),
                free.energy,
                plus.energy,
                jnp.linalg.norm(free.s - plus.s),
            ]))
        return jnp.stack(out)  # (2 dirs, 6)

    stacked = jax.vmap(per_example, in_axes=(None, 0, 0))(core, x_img, x_aud)
    m = stacked.reshape(-1, 6).mean(axis=0)
    return {
        "iters_free": float(m[0]),
        "iters_nudged": float(m[1]),
        "diverged_frac": float(m[2]),
        "energy_free": float(m[3]),
        "energy_nudged": float(m[4]),
        "grad_signal": float(m[5]),
        "beta": float(beta),
    }


EIG_FLOOR_SAFETY = 0.8


def auto_eig_floor(eta: float = config.CORE_ETA) -> float:
    """Most negative eigenvalue of `W` for which forward Euler stays stable.

    The relaxation is gradient descent on `E`, whose Hessian is about
    `I - diag(rho') W diag(rho')`, so its largest eigenvalue is about
    `1 + |lambda_min(W)|`. Euler is stable for `eta * (1 + |lambda_min|) < 2`,
    i.e. `lambda_min > -(2/eta - 1)`; the safety factor keeps a margin.
    Without it, training drives `lambda_min` past the bound and the solves stop
    converging (the EqProp gradient is then noise).
    """
    return -EIG_FLOOR_SAFETY * (2.0 / eta - 1.0)


def clip_spectrum(core: SymmetricCore, min_eig: float) -> SymmetricCore:
    """Project symmetric `W` so every eigenvalue is >= `min_eig` (jit-safe).

    Only the negative end is constrained: large positive eigenvalues give
    multiple attractors (the associative-memory regime) without making the
    Euler step oscillate.
    """
    W = 0.5 * (core.W + core.W.T)
    lam, V = jnp.linalg.eigh(W)
    W = (V * jnp.maximum(lam, min_eig)) @ V.T
    return core.with_params(0.5 * (W + W.T), core.b)


def spectral_radius(core: SymmetricCore) -> float:
    """Largest |eigenvalue| of the symmetrised W (stability diagnostic)."""
    W = np.asarray(core.W, dtype=np.float64)
    W = 0.5 * (W + W.T)
    return float(np.max(np.abs(np.linalg.eigvalsh(W))))


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def predict(
    core: SymmetricCore,
    source: jax.Array,
    src_is_img: bool,
    mode: str = "tanh",
    max_iters: int = config.CORE_MAX_ITERS,
    tol: float = config.CORE_TOL,
    eta: float = config.CORE_ETA,
) -> np.ndarray:
    """Free-phase prediction of the other modality for a batch of cues."""
    x = jnp.asarray(source)
    img = jnp.asarray(src_is_img)

    def one(src):
        s0, clamp, _out_mask, _tgt = core_direction(core, src, jnp.zeros_like(src), img)
        r = relax(core, s0, clamp, beta=0.0, max_iters=max_iters, tol=tol,
                  eta=eta, mode=mode)
        # Return only the predicted modality's block (d,), so callers need not
        # know the joint layout. The free output is used as-is (activation is a
        # monotone map, so nearest-neighbour ranking is unchanged).
        return output_block(r.s, src.shape[-1], src_is_img)

    pred = jax.vmap(one)(x) if x.ndim == 2 else one(x)
    return np.asarray(pred)


def retrieval_accuracy(
    pred: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    query_labels: np.ndarray,
) -> float:
    """Nearest-neighbour retrieval accuracy of the predicted target block.

    `pred` and `gallery_embeddings` must be in the same prepared (centred,
    normalised) space. A query is correct when its nearest gallery item shares
    its digit label. Association is label-mediated — there is no true paired
    instance — so this is the right target-modality retrieval metric.
    """
    p = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
    g = gallery_embeddings / np.maximum(
        np.linalg.norm(gallery_embeddings, axis=1, keepdims=True), 1e-8
    )
    nn = np.argmax(p @ g.T, axis=1)
    return float((gallery_labels[nn] == query_labels).mean())
