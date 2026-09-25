"""Fast sanity tests. No GPU and no network required.

`pytest -m "not slow"` runs these in seconds. They guard the invariants we have
already broken once — see TODO.md for each bug's history.
"""

from __future__ import annotations

import numpy as np
import pytest

from associative_learning import config, data

EMBEDDINGS_PRESENT = (config.EMBEDDINGS_DIR / "audio_train.npz").exists()
needs_data = pytest.mark.skipif(
    not EMBEDDINGS_PRESENT,
    reason="embeddings not downloaded; run: uv run generate_embeddings.py --download",
)


class TestConfig:
    def test_pooling_is_not_pooler_output(self):
        # `pooler_output` is randomly initialised in our checkpoints — using it
        # silently produced meaningless embeddings. Guard the choice.
        assert config.POOLING in ("mean", "cls")

    def test_audio_padding_masked_by_default(self):
        # Unmasked pooling is ~94% silence and collapses all clips together.
        assert config.AUDIO_MASK_PADDING is True

    def test_team_wide_wandb_values(self):
        # Everyone must log to the same project/entity or dashboards split.
        assert config.WANDB_PROJECT == "eq_prop"
        assert config.WANDB_ENTITY == "associative-learning"


@needs_data
class TestDataAPI:
    def test_shapes_and_dtypes(self):
        img, aud = data.load_all("train")
        assert img.dim == config.EMBEDDING_DIM == 768
        assert aud.dim == config.EMBEDDING_DIM
        assert img.embeddings.dtype == np.float32
        assert len(img) == 60_000 and len(aud) == 24_000

    def test_no_nans(self):
        for modality in ("image", "audio"):
            for split in ("train", "test"):
                e = data.load_embeddings(modality, split)
                assert not np.isnan(e.embeddings).any(), f"{modality}/{split} has NaN"

    def test_audio_carries_speaker_metadata(self):
        # Required for the speaker-disjoint split and gender analysis.
        aud = data.load_embeddings("audio", "train")
        assert aud.speaker_id is not None
        assert aud.gender is not None

    def test_split_is_speaker_disjoint(self):
        # Both upstream datasets leak speakers; ours must not.
        tr = data.load_embeddings("audio", "train")
        te = data.load_embeddings("audio", "test")
        data.assert_disjoint_speakers(tr, te)

    def test_test_split_is_gender_balanced(self):
        # The shipped AudioMNIST test set is only 8% female, which made gender
        # analysis meaningless. Ours is balanced.
        te = data.load_embeddings("audio", "test")
        assert (te.gender == 0).sum() == (te.gender == 1).sum()

    def test_pairs_are_label_matched_and_balanced(self):
        img, aud = data.load_all("train")
        x, y, labels = data.sample_pairs(img, aud, n=1000, rng=0)
        assert x.shape == y.shape == (1000, 768)
        assert labels.shape == (1000,)
        counts = np.bincount(labels, minlength=10)
        assert counts.min() == counts.max(), "pair sampling should be digit-balanced"

    def test_bad_modality_rejected(self):
        with pytest.raises(ValueError):
            data.load_embeddings("video", "train")


class TestTracking:
    def test_no_op_without_credentials(self, monkeypatch):
        # Tracking must never block training.
        from associative_learning import tracking

        monkeypatch.setattr(config, "WANDB_MODE", "disabled")
        t = tracking.Tracker(name="x")
        assert t.active is False
        t.log({"loss": 1.0}, step=0)   # must not raise
        t.log_summary({"a": 1})
        t.finish()

    def test_metric_names_are_stable(self):
        # Renaming these breaks comparability across everyone's runs.
        from associative_learning import tracking

        for name in (
            "METRIC_LOSS", "METRIC_ACC", "METRIC_ITERS_FREE",
            "METRIC_ITERS_NUDGED", "METRIC_DIVERGED", "METRIC_ENERGY_FREE",
            "METRIC_ENERGY_NUDGED", "METRIC_GRAD_SIGNAL", "METRIC_BETA",
        ):
            assert hasattr(tracking, name), f"missing canonical metric {name}"
