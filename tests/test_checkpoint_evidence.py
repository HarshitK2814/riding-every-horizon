"""Synthetic evidence collection: no network, TimesFM or GPU."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "checkpoint_evidence", Path(__file__).resolve().parents[1] / "scripts/v3/checkpoint_evidence.py")
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def test_inventory_hashes_bytes_and_reports_times(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"candidate weights")
    row = evidence.inventory(path)
    assert row["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["bytes"] == 17
    assert row["modified_utc"].endswith("+00:00")


@pytest.mark.parametrize("matches", [True, False])
def test_collection_never_promotes_matching_candidate_to_proven(tmp_path, monkeypatch, matches):
    revision = evidence.TimesFMForecaster.MODEL_REVISION
    model_dir = tmp_path / "models--google--timesfm-2.5-200m-pytorch"
    snapshot = model_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (model_dir / "refs").mkdir()
    (model_dir / "refs/main").write_text(revision)
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "config.json").write_text("{}")
    cache = tmp_path / "results/v3/cache"
    cache.mkdir(parents=True)
    (cache / "tsfm_signal.parquet").write_bytes(b"predictions")
    weight_hash = hashlib.sha256(b"weights").hexdigest()
    response = {"sha": revision, "siblings": [
        {"rfilename": "model.safetensors", "lfs": {"sha256": weight_hash if matches else "0" * 64}}]}
    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    monkeypatch.setattr(evidence, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(response).encode()))
    monkeypatch.setattr(evidence.importlib.metadata, "version", lambda p: "mock")
    monkeypatch.setattr(evidence.subprocess, "check_output",
                        lambda *a, **k: "commit time" if k.get("text") else b"predictions")
    manifest = evidence.collect(tmp_path)
    assert manifest["historical_checkpoint_status"] == "candidate_not_proven"
    assert manifest["forecast_to_checkpoint_linkage"] == "not_established"
    assert manifest["checkpoint_files"]["model.safetensors"]["matches_hf_lfs_sha256"] is matches
    assert manifest["forecast_cache"]["sha256"] == manifest["forecast_cache"]["git_head_blob_sha256"]
