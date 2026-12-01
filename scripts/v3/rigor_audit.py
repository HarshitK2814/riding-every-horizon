"""Read-only diagnostics on the frozen v3 snapshot; no performance claims."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from trend import data, model
from trend.v3.books import signal_frame

ROOT = Path(__file__).resolve().parents[2]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_checks(root: Path) -> dict:
    text = (root / "results/v3/DATA_VINTAGE.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| data/([^|]+?) \| `([0-9a-f]{64})` \|", text)
    if not rows:
        raise ValueError("No snapshot hashes found")
    return {name: sha(root / "snapshot" / name) == expected for name, expected in rows}


def exposure(weights: pd.DataFrame, cap: float) -> dict:
    gross = weights.abs().sum(axis=1)
    return {"days": len(gross), "max_gross": float(gross.max()),
            "days_over_target_cap": int((gross > cap + 1e-10).sum())}


def main() -> None:
    checks = snapshot_checks(ROOT)
    R = pd.read_parquet(ROOT / "snapshot/processed/returns.parquet")
    cfg = model.TrendConfig.from_yaml(yaml.safe_load((ROOT / "configs/strategy.yaml").read_text()))
    cache = ROOT / "results/v3/cache/tsfm_signal.parquet"
    long = pd.read_parquet(cache)
    sig = signal_frame(long, R.index)
    inst = data.instrument_table()
    weights = {"v1_blend": model.backtest(R, inst, cfg)["weights"],
               "tsfm_blend": model.backtest(R, inst, cfg, sig=sig)["weights"]}
    log = pd.read_csv(ROOT / "snapshot/processed/cleaning_log.csv")
    result = {
        "snapshot_hashes_match": checks,
        "prereg_v3_sha256": sha(ROOT / "research/preregistration_v3.md"),
        "tsfm_signal_cache_sha256": sha(cache),
        "timesfm_checkpoint_revision_and_hash": "unknown; original run did not pin or record them",
        "timesfm_training_overlap": "unknown; historical results remain contaminated/seen as registered",
        "next_day_reversal_cleaned_rows": int(log["reason"].eq("bad print (reverses next day)").sum()),
        "signal_cache_duplicate_date_instrument_horizon_rows": int(long.duplicated(["date", "inst", "horizon"]).sum()),
        "signal_cache_nonfinite_or_out_of_bounds": int((~long["sig"].between(-1, 1)).sum()),
        "exposure_after_buffer": {name: exposure(w, cfg.max_leverage) for name, w in weights.items()},
    }
    print(json.dumps(result, indent=2))
    if not all(checks.values()):
        raise SystemExit("Snapshot hash mismatch")


if __name__ == "__main__":
    main()
