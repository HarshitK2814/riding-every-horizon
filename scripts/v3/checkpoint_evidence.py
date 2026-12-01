"""Inventory existing bytes and current HF metadata; never download weights or run inference.

Usage: python scripts/v3/checkpoint_evidence.py [--output research/checkpoint_evidence.json]
An output path must be new, so a later inventory cannot silently replace earlier evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from trend.v3.tsfm import TimesFMForecaster

ROOT = Path(__file__).resolve().parents[2]


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def inventory(path):
    stat = path.stat()
    result = {
        "bytes": stat.st_size if path.is_file() else None,
        "created_utc": utc(stat.st_birthtime) if hasattr(stat, "st_birthtime") else None,
        "modified_utc": utc(stat.st_mtime),
    }
    if path.is_file():
        with path.open("rb") as stream:
            result["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def collect(hub_cache):
    model_id, revision = TimesFMForecaster.MODEL_ID, TimesFMForecaster.MODEL_REVISION
    cache_relative = Path("models--" + model_id.replace("/", "--"))
    snapshot = hub_cache / cache_relative / "snapshots" / revision
    endpoint = f"https://huggingface.co/api/models/{model_id}/revision/{revision}?blobs=true"
    with urlopen(endpoint, timeout=30) as response:
        body = response.read()
    checked = datetime.now(timezone.utc).isoformat()
    remote = json.loads(body)
    if remote["sha"] != revision:
        raise ValueError("HF revision response does not match requested commit")
    with urlopen(f"https://huggingface.co/api/models/{model_id}", timeout=30) as response:
        current_body = response.read()
    current = json.loads(current_body)
    files = {p.name: inventory(p) for p in sorted(snapshot.iterdir()) if p.is_file()}
    if not {"config.json", "model.safetensors"}.issubset(files):
        raise ValueError("candidate snapshot lacks config or weights")
    siblings = {p["rfilename"]: p for p in remote["siblings"]}
    for name, entry in files.items():
        lfs = siblings.get(name, {}).get("lfs", {})
        if "sha256" in lfs:
            entry["hf_lfs_sha256"] = lfs["sha256"]
            entry["matches_hf_lfs_sha256"] = entry["sha256"] == lfs["sha256"]
    ref = hub_cache / cache_relative / "refs/main"
    forecast_path = "results/v3/cache/tsfm_signal.parquet"
    git_blob = subprocess.check_output(["git", "show", f"HEAD:{forecast_path}"], cwd=ROOT)
    git_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H %cI", "--", forecast_path], cwd=ROOT, text=True).strip()
    return {
        "schema_version": 1,
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "historical_checkpoint_status": "candidate_not_proven",
        "forecast_to_checkpoint_linkage": "not_established",
        "training_data_independence": "not_established",
        "scope": "Present local bytes, filesystem times and present API metadata only; no inference rerun.",
        "limitations": [
            "Filesystem times can reflect copies, restores or edits; they are not authenticated run records.",
            "Earlier cache times and matching current API revision support a candidate, not historical use.",
            "Forecast SHA256 identifies predictions, not the checkpoint that produced them.",
            "No contemporaneous run record binds checkpoint hashes/revision to these forecast bytes.",
            "A revision pin for future loads does not establish historical weights or training-data exclusion.",
        ],
        "model_id": model_id,
        "candidate_revision": revision,
        "local_snapshot_relative_to_hf_hub_cache": (cache_relative / "snapshots" / revision).as_posix(),
        "local_snapshot_directory": inventory(snapshot),
        "local_main_ref": {"value": ref.read_text().strip(), **inventory(ref)},
        "checkpoint_files": files,
        "forecast_cache": {
            "path": forecast_path,
            **inventory(ROOT / forecast_path),
            "git_head_blob_sha256": hashlib.sha256(git_blob).hexdigest(),
            "last_change_commit_and_committer_time": git_commit,
        },
        "api": {
            "revision_endpoint": endpoint,
            "checked_utc": checked,
            "revision_response_sha256": hashlib.sha256(body).hexdigest(),
            "revision": remote["sha"],
            "last_modified": remote.get("lastModified"),
            "current_endpoint": f"https://huggingface.co/api/models/{model_id}",
            "current_checked_utc": datetime.now(timezone.utc).isoformat(),
            "current_response_sha256": hashlib.sha256(current_body).hexdigest(),
            "current_revision": current["sha"],
            "current_matches_candidate": current["sha"] == revision,
        },
        "installed_versions": {p: importlib.metadata.version(p)
                               for p in ("timesfm", "huggingface_hub", "torch")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    parser.add_argument("--hf-cache", type=Path,
                        default=Path(os.environ.get("HF_HUB_CACHE", default_home / "hub")))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = json.dumps(collect(args.hf_cache), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(evidence)
    else:
        print(evidence, end="")
