"""Loader contract tests: no TimesFM import, weights, network or GPU required."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trend.v3.tsfm import TimesFMForecaster


@pytest.fixture
def loader(monkeypatch):
    inner = SimpleNamespace(to=Mock(), device="auto", device_count=2)
    model = SimpleNamespace(model=inner, compile=Mock())

    # Explicit keyword-only revision matches the installed Hub mixin signature.
    def load(pretrained_model_name_or_path, *, revision):
        assert pretrained_model_name_or_path == TimesFMForecaster.MODEL_ID
        seen.append(revision)
        return model

    seen = []
    load_mock = Mock(side_effect=load)
    monkeypatch.setitem(sys.modules, "timesfm", SimpleNamespace(
        TimesFM_2p5_200M_torch=SimpleNamespace(from_pretrained=load_mock),
        ForecastConfig=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        set_float32_matmul_precision=Mock(), device=lambda name: name))
    return model, load_mock, seen


def test_default_load_passes_exact_revision(loader):
    model, load, seen = loader
    fc = TimesFMForecaster()
    assert seen == ["1d952420fba87f3c6dee4f240de0f1a0fbc790e3"]
    assert fc.revision == seen[0]
    assert fc.m is model
    load.assert_called_once_with(TimesFMForecaster.MODEL_ID, revision=fc.revision)
    assert model.compile.call_args.args[0]["max_horizon"] == 256


def test_explicit_commit_and_cpu_device_before_compile(loader):
    model, _, seen = loader

    def check_compile(config):
        assert model.model.device == "cpu"
        assert model.model.device_count == 1
        model.model.to.assert_called_once_with("cpu")
        assert config["per_core_batch_size"] == 4

    model.compile.side_effect = check_compile
    fc = TimesFMForecaster(device="cpu", per_core_batch_size=4, revision="a" * 40)
    assert seen == [fc.revision] == ["a" * 40]
    model.compile.assert_called_once()


@pytest.mark.parametrize("revision", [None, "", "main", "v1", "1d95242", "g" * 40])
def test_mutable_or_invalid_revision_rejected_before_load(loader, revision):
    _, load, _ = loader
    with pytest.raises(ValueError, match="immutable"):
        TimesFMForecaster(revision=revision)
    load.assert_not_called()


def test_failed_pinned_load_does_not_fall_back_to_latest(loader):
    model, load, _ = loader
    load.side_effect = OSError("pinned weights unavailable")
    with pytest.raises(OSError, match="pinned weights unavailable"):
        TimesFMForecaster()
    load.assert_called_once_with(TimesFMForecaster.MODEL_ID, revision=TimesFMForecaster.MODEL_REVISION)
    model.compile.assert_not_called()
