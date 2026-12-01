"""Independent timing, accounting, exposure and provenance checks."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from trend import data, model

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rigor_audit", ROOT / "scripts/v3/rigor_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_snapshot_integrity_and_mutation(tmp_path):
    assert all(audit.snapshot_checks(ROOT).values())
    target = tmp_path / "snapshot/processed"
    target.mkdir(parents=True)
    (tmp_path / "results/v3").mkdir(parents=True)
    (target / "x").write_bytes(b"wrong")
    (tmp_path / "results/v3/DATA_VINTAGE.md").write_text(
        "| data/processed/x | `" + audit.sha(target / "x") + "` |", encoding="utf-8")
    assert audit.snapshot_checks(tmp_path)["processed/x"]
    (target / "x").write_bytes(b"changed")
    assert not audit.snapshot_checks(tmp_path)["processed/x"]


def test_registered_v1_and_v3_files_remain_frozen():
    assert audit.sha(ROOT / "research/preregistration.md").startswith("2cca1fec34d9")
    assert audit.sha(ROOT / "research/preregistration_v3.md").startswith("6451a846e036")


def test_lagged_gross_and_cost_reconcile_independently():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2010-01-01", periods=400)
    R = pd.DataFrame(rng.normal(0, .01, (400, 2)), index=idx, columns=["a", "b"])
    inst = pd.DataFrame({"sector": ["x", "y"], "cost_bp": [2., 3.], "rolls": [4, 6]}, index=R.columns)
    result = model.backtest(R, inst, model.TrendConfig())
    w = result["weights"]
    t = result["net"].index[-1]
    i = idx.get_loc(t)
    previous, before = w.iloc[i-1], w.iloc[i-2]
    gross = float((previous * R.iloc[i]).sum())
    cost = float(((previous - before).abs() * inst.cost_bp / 10000).sum()
                 + (previous.abs() * 2 * inst.cost_bp / 10000 * inst.rolls / 252).sum())
    assert np.isclose(result["gross"].loc[t], gross)
    assert np.isclose(result["cost"].loc[t], cost)
    assert np.isclose(result["net"].loc[t], gross - cost)


def test_buffer_can_breach_pre_buffer_gross_cap():
    w = pd.DataFrame([[3., 3.], [2., 4.]])
    unit = pd.DataFrame([[10., 10.], [10., 10.]])
    held = model.apply_buffer(w, unit, .15)
    assert audit.exposure(held, 6.)["days_over_target_cap"] == 0
    w.iloc[1] = [3.5, 2.5]
    unit.iloc[1] = [1., 10.]
    held = model.apply_buffer(w, unit, .1)
    assert audit.exposure(held, 6.)["days_over_target_cap"] == 1


def test_cleaning_can_revise_prior_day_using_next_day(tmp_path, monkeypatch):
    idx = pd.bdate_range("2020-01-01", periods=90)
    rng = np.random.default_rng(4)
    returns = rng.normal(0, .001, len(idx))
    returns[-8:-6] = [.2, -.5]  # Keep an unrelated logged pair in both variants.
    returns[-2:] = [.8, -.8]
    prices = pd.DataFrame({"A": 100 * np.cumprod(1 + returns)}, index=idx)
    prices.to_parquet(tmp_path / "close.parquet")
    monkeypatch.setattr(data, "RAW", tmp_path)
    monkeypatch.setattr(data, "instrument_table", lambda: pd.DataFrame({"sector": ["equities"]}, index=["A"]))
    full, _ = data.clean_returns(outlier_z=5)
    prices.iloc[-1, 0] = prices.iloc[-2, 0] * 1.001
    prices.to_parquet(tmp_path / "close.parquet")
    changed, _ = data.clean_returns(outlier_z=5)
    assert full.loc[idx[-2], "A"] == 0
    assert changed.loc[idx[-2], "A"] > .19
