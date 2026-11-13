"""Fast tests for the EqProp core. No GPU and no network required.

The gradient tests are the important ones: the EqProp constants and sign are
easy to get wrong (they were, twice, during development), so we pin the local
estimator against autodiff of the unrolled free-phase loss at a tiny dimension.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from associative_learning import eqprop as ep
from associative_learning import tracking

# Test at a small dimension (toy D) so a long-unrolled autodiff reference fits
# in GPU memory and the solve is fast. The estimator's algebra does not depend
# on 768, so validating here validates the full-size path.
TD = 8
TN = 2 * TD


def _core(key, td=TD, gain=0.3, hidden=0, hidden_act="tanh"):
    """Init a tail-resized SymmetricCore directly (module D/N stay 768)."""
    n = 2 * td + hidden
    w = jax.random.normal(key, (n, n)) * (gain / jnp.sqrt(n))
    return ep.SymmetricCore(W=0.5 * (w + w.T), b=jnp.zeros(n), n_hidden=hidden,
                            hidden_act=hidden_act)


def _toy_pair(key, td=TD):
    k1, k2, k3 = jax.random.split(key, 3)
    base = jax.random.normal(k1, (td,))
    img = base + 0.1 * jax.random.normal(k2, (td,))
    aud = base + 0.1 * jax.random.normal(k3, (td,))
    return img / jnp.linalg.norm(img), aud / jnp.linalg.norm(aud)


def _batch(key, n=16, td=TD, noise=0.1):
    k1, k2, k3 = jax.random.split(key, 3)
    base = jax.random.normal(k1, (n, td))
    xi = base + noise * jax.random.normal(k2, (n, td))
    xa = base + noise * jax.random.normal(k3, (n, td))
    return (xi / jnp.linalg.norm(xi, axis=1, keepdims=True),
            xa / jnp.linalg.norm(xa, axis=1, keepdims=True))


def _unrolled_free_loss(core, x, y, src_is_img, steps=4000, eta=0.5):
    s0, clamp, out_mask, tgt = ep.core_direction(core, x, y, jnp.asarray(src_is_img))
    z = s0

    def body(z, _):
        if core.n_hidden == 0:  # written out independently of euler_step
            a = jnp.tanh(z)
            W = 0.5 * (core.W + core.W.T)
            z = z + eta * (-z + (1 - a**2) * (W @ a + core.b))
        else:
            z = ep.euler_step(core, z, clamp, s0, eta)
        return jnp.where(clamp, s0, z), None

    z, _ = jax.lax.scan(body, z, None, length=steps)
    return 0.5 * jnp.sum((out_mask * (core.act(z) - tgt)) ** 2)


def _pair_grads_manual(core, xi, xa, **kw):
    gs = jax.vmap(
        ep.pair_grads, in_axes=(None, 0, 0, None, None, None, None, None, None)
    )(core, xi, xa, True, kw.get("beta", 0.05), "tanh", 100, 1e-5, 0.5)
    return jax.tree.map(lambda z: jnp.mean(z, 0), gs)


class TestInit:
    def test_w_is_symmetric(self):
        c = ep.init_core(jax.random.PRNGKey(0))
        assert np.allclose(np.asarray(c.W), np.asarray(c.W).T, atol=1e-6)

    def test_init_is_contractive(self):
        c = ep.init_core(jax.random.PRNGKey(0), gain=0.3)
        assert ep.spectral_radius(c) < 1.0

    def test_cross_modal_blocks_are_nonzero(self):
        # Zero cross blocks would make the free phase predict an all-zero
        # vector for the unclamped modality; the init must not do that.
        W = np.asarray(ep.init_core(jax.random.PRNGKey(0)).W)
        assert np.abs(W[: ep.D, ep.D :]).max() > 0


class TestRelax:
    def test_converges_under_cap(self):
        c = _core(jax.random.PRNGKey(0))
        x, y = _toy_pair(jax.random.PRNGKey(1))
        s0, clamp, _, _ = ep.direction(x, y, jnp.asarray(True))
        r = ep.relax(c, s0, clamp, max_iters=2000, tol=1e-7)
        assert not bool(r.diverged)
        assert int(r.iters) < 2000
        assert np.allclose(np.asarray(r.s[:TD]), np.asarray(x), atol=1e-6)

    def test_iteration_cap_marks_divergence(self):
        c = _core(jax.random.PRNGKey(0))
        x, y = _toy_pair(jax.random.PRNGKey(1))
        s0, clamp, _, _ = ep.direction(x, y, jnp.asarray(True))
        r = ep.relax(c, s0, clamp, max_iters=1, tol=1e-12)
        assert bool(r.diverged)

    def test_euler_step_decreases_energy(self):
        # theta = 0 is the direction of steepest descent, so a small Euler step
        # cannot increase the energy; at the fixed point it is unchanged.
        c = _core(jax.random.PRNGKey(0))
        x, y = _toy_pair(jax.random.PRNGKey(2))
        s0, clamp, _, _ = ep.direction(x, y, jnp.asarray(True))
        s0 = jnp.where(clamp, s0, jnp.zeros_like(s0))
        e0 = c.energy(s0)
        s1 = ep.euler_step(c, s0, clamp, s0, eta=0.05)
        assert float(c.energy(s1)) <= float(e0) + 1e-6


class TestGradient:
    @pytest.mark.parametrize("src_is_img", [True, False])
    def test_symmetric_nudge_matches_autodiff(self, src_is_img):
        c = _core(jax.random.PRNGKey(3))
        x, y = _toy_pair(jax.random.PRNGKey(4))
        beta = 0.05
        plus = ep.nudged_fixed_point(c, x, y, jnp.asarray(src_is_img), beta)
        minus = ep.nudged_fixed_point(c, x, y, jnp.asarray(src_is_img), -beta)
        g = ep._eqprop_grads(c, plus.s, minus.s, beta, "tanh")
        ref = jax.grad(_unrolled_free_loss)(
            c, x, y, src_is_img
        )
        cos = float(
            jnp.sum(g.W * ref.W)
            / (jnp.linalg.norm(g.W) * jnp.linalg.norm(ref.W) + 1e-12)
        )
        assert cos > 0.999
        rel = float(jnp.linalg.norm(g.W - ref.W)) / float(jnp.linalg.norm(ref.W))
        assert rel < 0.05

    def test_symmetric_bias_is_second_order(self):
        # Symmetric nudging cancels the O(beta) error term, leaving O(beta^2);
        # plain nudging is only O(beta). That gap is the whole point.
        c = _core(jax.random.PRNGKey(5))
        x, y = _toy_pair(jax.random.PRNGKey(6))
        ref = jax.grad(_unrolled_free_loss)(c, x, y, True)

        def err(g):
            return float(jnp.linalg.norm(g.W - ref.W)) / float(jnp.linalg.norm(ref.W))

        sym, plain = {}, {}
        for beta in (0.2, 0.1, 0.05):
            plus = ep.nudged_fixed_point(c, x, y, jnp.asarray(True), beta)
            minus = ep.nudged_fixed_point(c, x, y, jnp.asarray(True), -beta)
            sym[beta] = err(ep._eqprop_grads(c, plus.s, minus.s, beta, "tanh"))
            s0, clamp, _, _ = ep.direction(x, y, jnp.asarray(True))
            free = ep.relax(c, s0, clamp, max_iters=4000, tol=1e-12)
            plain[beta] = err(ep._plain_grads(c, free.s, plus.s, beta, "tanh"))

        # Halving beta shrinks the symmetric error ~4x, the plain error ~2x.
        assert sym[0.1] / sym[0.05] > 2.5
        assert plain[0.2] / plain[0.1] < 3.0
        assert sym[0.05] < plain[0.05]

    def test_batch_estimator_matches_autodiff_mean(self):
        # The batch backward is the mean of pair_grads; check that mean against
        # autodiff of the batch-summed unrolled free loss.
        c = _core(jax.random.PRNGKey(7))
        xi, xa = _batch(jax.random.PRNGKey(8), n=6)
        g = _pair_grads_manual(c, xi, xa, beta=0.1)
        ref = jax.grad(
            lambda core: jnp.mean(
                jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xi, xa, True
                )
                + jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xa, xi, False
                )
            )
        )(c)
        cos = float(
            jnp.sum(g.W * ref.W)
            / (jnp.linalg.norm(g.W) * jnp.linalg.norm(ref.W) + 1e-12)
        )
        assert cos > 0.999

    def test_directional_loss_matches_autodiff(self):
        # Distinct pairs per direction: img->aud on (xi, xa), aud->img on (ya, yi).
        # The custom-VJP gradient must match autodiff of the matching unrolled loss,
        # so a direction never trains on the other direction's pairs.
        c = _core(jax.random.PRNGKey(11))
        xi, xa = _batch(jax.random.PRNGKey(12), n=5)
        yi, ya = _batch(jax.random.PRNGKey(13), n=5)
        loss = ep.make_directional_eqprop_loss(beta=0.05, max_iters=4000, tol=1e-9)
        g = jax.grad(lambda core: loss(core, xi, xa, ya, yi)[0])(c)
        ref = jax.grad(
            lambda core: jnp.mean(
                jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xi, xa, True
                )
                + jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, ya, yi, False
                )
            )
        )(c)
        cos = float(
            jnp.sum(g.W * ref.W)
            / (jnp.linalg.norm(g.W) * jnp.linalg.norm(ref.W) + 1e-12)
        )
        assert cos > 0.999

    def test_clean_loss_is_directional_special_case(self):
        c = _core(jax.random.PRNGKey(14))
        xi, xa = _batch(jax.random.PRNGKey(15), n=4)
        clean = ep.make_eqprop_loss(beta=0.05)
        direc = ep.make_directional_eqprop_loss(beta=0.05)
        g1 = jax.grad(lambda core: clean(core, xi, xa)[0])(c)
        g2 = jax.grad(lambda core: direc(core, xi, xa, xa, xi)[0])(c)
        assert np.allclose(np.asarray(g1.W), np.asarray(g2.W), atol=1e-7)
        assert np.allclose(np.asarray(g1.b), np.asarray(g2.b), atol=1e-7)


class TestTrainStep:
    def test_pair_grads_descent_decreases_loss(self):
        c = _core(jax.random.PRNGKey(9))
        xi, xa = _batch(jax.random.PRNGKey(10), n=16)
        opt = optax.adam(1e-3)
        state = opt.init(c)

        def batch_loss(core):
            return jnp.mean(
                jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xi, xa, True
                )
                + jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xa, xi, False
                )
            )

        first = float(batch_loss(c))
        for _ in range(40):
            g = _pair_grads_manual(c, xi, xa)
            updates, state = opt.update(g, state, c)
            c = eqx.apply_updates(c, updates).synced()
        last = float(batch_loss(c))
        assert last < first
        assert ep.spectral_radius(c) < 2.0  # within the eta stability bound

    def test_full_size_train_step_runs_and_symmetry_holds(self):
        # Exercises make_train_step (module D), jit+vmap+custom_vjp end to end.
        core = ep.init_core(jax.random.PRNGKey(0))
        xi, xa = _batch(jax.random.PRNGKey(1), n=4, td=ep.D)
        opt = optax.adam(3e-4)
        train_step, _ = ep.make_train_step(opt, algo="eqprop", beta=0.1)
        state = opt.init(core)
        losses = []
        for _ in range(5):
            core, state, loss, info = train_step(core, state, xi, xa)
            losses.append(float(loss))
        assert all(np.isfinite(losses)) and losses[-1] < losses[0]
        assert np.allclose(np.asarray(core.W), np.asarray(core.W).T, atol=1e-6)
        assert np.all(np.isfinite(np.asarray(info.energy_free)))

    def test_clip_spectrum_floors_only_negative_end(self):
        c = _core(jax.random.PRNGKey(16), gain=3.0)
        before = np.linalg.eigvalsh(np.asarray(c.W, np.float64))
        assert before[0] < -1.0  # the test needs something to clip
        clipped = ep.clip_spectrum(c, -1.0)
        W = np.asarray(clipped.W, np.float64)
        after = np.linalg.eigvalsh(W)
        assert np.allclose(W, W.T, atol=1e-6)
        assert after[0] >= -1.0 - 1e-5
        # Eigenvalues above the floor are untouched.
        assert np.allclose(after[before >= -1.0], before[before >= -1.0], atol=1e-5)

    def test_auto_eig_floor_keeps_euler_stable(self):
        for eta in (0.25, 0.5, 1.0):
            assert eta * (1.0 - ep.auto_eig_floor(eta)) < 2.0

    def test_train_step_with_floor_respects_it(self):
        core = ep.init_core(jax.random.PRNGKey(0))
        xi, xa = _batch(jax.random.PRNGKey(1), n=4, td=ep.D)
        opt = optax.adam(3e-2)  # large steps, so the floor has work to do
        floor = -0.5
        train_step, _ = ep.make_train_step(opt, algo="eqprop", beta=0.1, min_eig=floor)
        state = opt.init(core)
        for _ in range(3):
            core, state, _, _ = train_step(core, state, xi, xa)
        assert np.linalg.eigvalsh(np.asarray(core.W, np.float64))[0] >= floor - 1e-4

    def test_bptt_fallback_runs(self):
        core = ep.init_core(jax.random.PRNGKey(0))
        xi, xa = _batch(jax.random.PRNGKey(1), n=4, td=ep.D)
        opt = optax.adam(3e-4)
        train_step, _ = ep.make_train_step(opt, algo="bptt", bptt_steps=20)
        state = opt.init(core)
        core, state, loss, _ = train_step(core, state, xi, xa)
        assert np.isfinite(float(loss))


class TestDiagnostics:
    def test_diagnostics_keys_are_canonical(self):
        c = _core(jax.random.PRNGKey(11))
        xi, xa = _batch(jax.random.PRNGKey(12), n=4)
        m = ep.diagnostics(c, xi, xa, beta=0.1)
        assert set(m) == {
            tracking.METRIC_ITERS_FREE,
            tracking.METRIC_ITERS_NUDGED,
            tracking.METRIC_DIVERGED,
            tracking.METRIC_ENERGY_FREE,
            tracking.METRIC_ENERGY_NUDGED,
            tracking.METRIC_GRAD_SIGNAL,
            tracking.METRIC_BETA,
        }
        assert np.isfinite(list(m.values())).all()


class TestRetrieval:
    def test_perfect_predictions_score_one(self):
        rng = np.random.default_rng(0)
        g = rng.normal(size=(100, 16))
        labels = np.tile(np.arange(10), 10)
        assert ep.retrieval_accuracy(g, g, labels, labels) == 1.0

    def test_chance_level_is_about_one_in_ten(self):
        rng = np.random.default_rng(0)
        pred = rng.normal(size=(2000, 16))
        gallery = rng.normal(size=(2000, 16))
        labels = np.tile(np.arange(10), 200)
        acc = ep.retrieval_accuracy(pred, gallery, labels, labels)
        assert 0.05 < acc < 0.15


class TestPredict:
    def test_predict_returns_target_block_shape(self):
        c = _core(jax.random.PRNGKey(0))
        xi, xa = _batch(jax.random.PRNGKey(1), n=5)
        p_img2aud = ep.predict(c, xi, src_is_img=True)
        p_aud2img = ep.predict(c, xa, src_is_img=False)
        assert p_img2aud.shape == (5, TD)
        assert p_aud2img.shape == (5, TD)


class TestHidden:
    """Free hidden units appended after the two modality blocks."""

    def test_init_core_adds_hidden_units(self):
        c = ep.init_core(jax.random.PRNGKey(0), n_hidden=64)
        assert c.W.shape == (ep.N + 64, ep.N + 64)
        assert c.b.shape == (ep.N + 64,)
        assert ep.hidden_size(c, ep.D) == 64
        assert np.allclose(np.asarray(c.W), np.asarray(c.W).T, atol=1e-6)

    def test_direction_pads_hidden_as_free_and_untargeted(self):
        x, y = _toy_pair(jax.random.PRNGKey(1))
        s0, clamp, out_mask, tgt = ep.direction(x, y, jnp.asarray(True), n_hidden=5)
        assert s0.shape == clamp.shape == out_mask.shape == tgt.shape == (TN + 5,)
        assert not bool(clamp[TN:].any())
        assert float(jnp.abs(out_mask[TN:]).sum()) == 0.0
        assert float(jnp.abs(s0[TN:]).sum()) == 0.0
        # The visible layout is unchanged by the padding.
        ref = ep.direction(x, y, jnp.asarray(True))
        for a, r in zip((s0, clamp, out_mask, tgt), ref, strict=True):
            assert np.array_equal(np.asarray(a[:TN]), np.asarray(r))

    @pytest.mark.parametrize("hidden_act", ["tanh", "hardsig"])
    def test_directional_loss_with_hidden_matches_autodiff(self, hidden_act):
        # Hidden units must get the right EqProp gradient too: they are free in
        # every phase, so their Hebbian terms come from the same two equilibria.
        # For hardsig the dynamics are projected onto [0, 1]; the estimator
        # still holds because the active set is the same at both equilibria.
        c = _core(jax.random.PRNGKey(21), hidden=6, gain=0.6, hidden_act=hidden_act)
        if hidden_act == "hardsig":  # bias half the units on so both regimes occur
            c = c.with_params(c.W, c.b.at[TN:].set(jnp.array([.3, -.3, .3, -.3, .3, .3])))
        xi, xa = _batch(jax.random.PRNGKey(22), n=5)
        yi, ya = _batch(jax.random.PRNGKey(23), n=5)
        loss = ep.make_directional_eqprop_loss(beta=0.05, max_iters=4000, tol=1e-9)
        g = jax.grad(lambda core: loss(core, xi, xa, ya, yi)[0])(c)
        ref = jax.grad(
            lambda core: jnp.mean(
                jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, xi, xa, True
                )
                + jax.vmap(_unrolled_free_loss, in_axes=(None, 0, 0, None))(
                    core, ya, yi, False
                )
            )
        )(c)
        for blk in (np.s_[:TN, TN:], np.s_[:, :]):  # visible-hidden block, and all of W
            gw, rw = g.W[blk], ref.W[blk]
            cos = float(jnp.sum(gw * rw) / (jnp.linalg.norm(gw) * jnp.linalg.norm(rw) + 1e-12))
            assert cos > 0.999, (blk, cos)

    def test_hardsig_hidden_state_stays_in_unit_box(self):
        c = _core(jax.random.PRNGKey(26), hidden=10, gain=3.0, hidden_act="hardsig")
        x, y = _toy_pair(jax.random.PRNGKey(27))
        s0, clamp, _, _ = ep.core_direction(c, x, y, jnp.asarray(True))
        r = ep.relax(c, s0, clamp, max_iters=300)
        h = np.asarray(r.s[TN:])
        assert h.min() >= 0.0 and h.max() <= 1.0

    def test_hardsig_is_nonlinear_at_small_scale(self):
        # The point of hardsig: at the core's input scale (~0.04 per element)
        # tanh is ~linear but a kinked activation is not.
        s = jnp.linspace(-0.05, 0.05, 11)
        lin = lambda f: float(jnp.max(jnp.abs(f(s) - s)))  # noqa: E731
        assert lin(jnp.tanh) < 1e-4
        assert lin(lambda v: ep.activation(v, "hardsig")) > 0.04

    def test_init_core_hidden_defaults_to_hardsig(self):
        c = ep.init_core(jax.random.PRNGKey(0), n_hidden=4)
        assert c.hidden_act == "hardsig" and c.n_hidden == 4
        assert ep.init_core(jax.random.PRNGKey(0)).hidden_act == "tanh"

    def test_predict_with_hidden_returns_target_block(self):
        c = _core(jax.random.PRNGKey(24), hidden=7)
        xi, xa = _batch(jax.random.PRNGKey(25), n=4)
        assert ep.predict(c, xi, src_is_img=True).shape == (4, TD)
        assert ep.predict(c, xa, src_is_img=False).shape == (4, TD)
