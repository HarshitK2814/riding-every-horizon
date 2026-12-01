"""Exploratory v1 sensitivity on the frozen snapshot; prints only, never writes results."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import yaml

from trend import data, model


def main():
    data.RAW = data.ROOT / "snapshot/raw"
    frozen = pd.read_parquet(data.ROOT / "snapshot/processed/returns.parquet")
    legacy, _ = data.clean_returns()
    causal, _ = data.clean_returns(causal=True)
    legacy = legacy.reindex(frozen.index)
    causal = causal.reindex(frozen.index)
    if not np.allclose(legacy, frozen[legacy.columns], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("Rebuilt legacy returns do not match frozen panel")
    corrected = frozen.copy()
    corrected[causal.columns] = causal
    cfg = model.TrendConfig.from_yaml(yaml.safe_load((data.ROOT / "configs/strategy.yaml").read_text()))
    inst = data.instrument_table()
    results = {}
    reference = None
    for label, returns, capped in (("legacy", frozen, False), ("causal_only", corrected, False),
                                   ("cap_only", frozen, True), ("both", corrected, True)):
        run = model.backtest(returns, inst, replace(cfg, enforce_buffered_cap=capped))
        if reference is None:
            reference = run["net"]
        gross = run["weights"].abs().sum(axis=1)
        difference = run["net"].subtract(reference, fill_value=0)
        results[label] = {"max_gross": float(gross.max()),
                          "days_over_cap": int((gross > cfg.max_leverage + 1e-10).sum()),
                          "sum_daily_net_difference_bp": float(difference.sum() * 10000),
                          "days_daily_net_changed": int((difference.abs() > 1e-12).sum())}
    changed = ~np.isclose(legacy, causal, rtol=0, atol=1e-12, equal_nan=True)
    print(json.dumps({"changed_return_cells": int(changed.sum().sum()), "runs": results}, indent=2))


if __name__ == "__main__":
    main()
