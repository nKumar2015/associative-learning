"""Baseline runners: --degradations accepts every type and routes it consistently.

Regression test: both runners built their choices from IMAGE_MASKS / AUDIO_MASKS
only, so `noise` (an IMAGE_TRANSFORM) was rejected. Parsing only; no encoding,
no training (the data / cue builders are stubbed).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from associative_learning import harness

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
RUNNERS = ("run_linear_baseline", "run_infonce_baseline")
ALL7 = [*harness.ALL_DEGRADATIONS["image"], *harness.ALL_DEGRADATIONS["audio"]]


def _load(name: str):
    # run_infonce_baseline imports helpers from run_linear_baseline by module name.
    if str(EXPERIMENTS) not in sys.path:
        sys.path.insert(0, str(EXPERIMENTS))
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(params=RUNNERS)
def runner(request):
    return _load(request.param)


def test_all_seven_types_known():
    assert len(ALL7) == 7
    assert set(ALL7) == {"patch", "occlusion", "pixel", "noise", "time", "truncation", "freq"}


def test_every_type_parses_and_splits_by_modality(runner):
    args = runner._parse_args(["--degradations", *ALL7])
    split = harness.split_degradations(args.degradations)
    assert split == {m: tuple(v) for m, v in harness.ALL_DEGRADATIONS.items()}
    harness.check_degradations(split)


def test_noise_alone_with_an_audio_type(runner):
    args = runner._parse_args(["--degradations", "noise", "freq"])
    assert harness.split_degradations(args.degradations) == {
        "image": ("noise",), "audio": ("freq",),
    }


def test_default_is_still_the_original_four(runner):
    args = runner._parse_args([])
    assert harness.split_degradations(args.degradations) == harness.DEGRADATIONS


def test_unknown_type_still_rejected(runner):
    with pytest.raises(SystemExit):
        runner._parse_args(["--degradations", "blur"])


class _Stop(Exception):
    pass


def test_linear_degtrained_trains_on_tested_types(monkeypatch):
    mod = _load("run_linear_baseline")
    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(mod.harness, "run", fake_run)
    with pytest.raises(_Stop):
        mod.main(["--degradations", *ALL7])
    # harness.run passes this one dict to both build_test_cues and build_train_cues.
    assert seen["degradations"] == {m: tuple(v) for m, v in harness.ALL_DEGRADATIONS.items()}


def test_infonce_degtrained_trains_on_tested_types(monkeypatch):
    mod = _load("run_infonce_baseline")
    seen = {}
    fake = SimpleNamespace(embeddings=[[0.0]], label=[0])
    monkeypatch.setattr(mod.data, "load_all", lambda split: (fake, fake))

    def fake_test_cues(**kw):
        seen["test"] = kw["degradations"]
        return SimpleNamespace()

    def fake_train_cues(**kw):
        seen["train"] = kw["degradations"]
        raise _Stop

    monkeypatch.setattr(mod.harness, "build_test_cues", fake_test_cues)
    monkeypatch.setattr(mod.harness, "build_train_cues", fake_train_cues)
    with pytest.raises(_Stop):
        mod.main(["--degradations", *ALL7, "--methods", "infonce_degtrained"])
    assert seen["test"] == seen["train"]
    assert seen["train"] == {m: tuple(v) for m, v in harness.ALL_DEGRADATIONS.items()}


def test_default_result_names_unchanged():
    """Committed results stay where they are unless --result-name is passed."""
    assert _load("run_linear_baseline")._parse_args([]).result_name == "baseline_linear"
    inf = _load("run_infonce_baseline")._parse_args([])
    assert inf.result_name == "baseline_infoNCE" and inf.linear_result == "baseline_linear"
