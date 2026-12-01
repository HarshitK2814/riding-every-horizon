"""Regression tests for opt-in corrections; historical defaults remain unchanged."""
import numpy as np
import pandas as pd
import pytest

from trend import data, model


def test_causal_cleaning_is_prefix_invariant(tmp_path, monkeypatch):
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2020-01-01", periods=100)
    returns = rng.normal(0, .001, (100, 2))
    returns[80:82, 0] = [.8, -.8]
    prices = pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=dates, columns=["A", "B"])
    monkeypatch.setattr(data, "RAW", tmp_path)
    monkeypatch.setattr(data, "instrument_table", lambda: pd.DataFrame(
        {"sector": ["equities", "equities"]}, index=prices.columns))
    prices.to_parquet(tmp_path / "close.parquet")
    full, log = data.clean_returns(outlier_z=5, causal=True)
    assert full.loc[dates[80], "A"] > .7
    assert not log.reason.str.contains("reverses").any()
    for end in (80, 81, 82, 95):
        prices.iloc[:end].to_parquet(tmp_path / "close.parquet")
        partial, _ = data.clean_returns(outlier_z=5, causal=True)
        pd.testing.assert_frame_equal(partial, full.loc[partial.index])


def test_buffer_cap_uses_actual_previous_holdings_and_costs():
    target = pd.DataFrame([[3., 3.], [3.5, 2.5], [3.5, 2.5]], columns=["a", "b"])
    unit = pd.DataFrame([[10., 10.], [1., 10.], [10., 10.]], columns=target.columns)
    w = model.apply_buffer(target, unit, .1, max_leverage=6.)
    np.testing.assert_allclose(w.iloc[1], [3.5 * 6 / 6.5, 3 * 6 / 6.5])
    np.testing.assert_allclose(w.iloc[2], w.iloc[1])
    assert (w.abs().sum(axis=1) <= 6 + 1e-12).all()
    inst = pd.DataFrame({"cost_bp": [10., 10.], "rolls": [0., 0.]}, index=target.columns)
    assert model.costs(w, inst).iloc[1] == pytest.approx((w.iloc[1] - w.iloc[0]).abs().sum() / 1000)
    assert model.costs(w, inst).iloc[2] == 0


def test_cap_zero_buffer_and_invalid_caps():
    target = pd.DataFrame([[4., -4.], [0., 0.]])
    unit = target.abs()
    w = model.apply_buffer(target, unit, 0, max_leverage=6)
    np.testing.assert_allclose(w.to_numpy(), [[3., -3.], [0., 0.]])
    integer_target = pd.DataFrame([[4, -3]])
    np.testing.assert_allclose(model.apply_buffer(integer_target, integer_target.abs(), 0, 6).to_numpy(),
                               [[24 / 7, -18 / 7]])
    pd.testing.assert_frame_equal(model.apply_buffer(target, unit, 0), target)
    for cap in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            model.apply_buffer(target, unit, .1, cap)


def test_backtest_cap_and_legacy_defaults():
    rng = np.random.default_rng(4)
    R = pd.DataFrame(rng.normal(0, .001, (500, 3)), columns=list("abc"))
    inst = pd.DataFrame({"sector": list("xyz"), "cost_bp": [1.] * 3, "rolls": [0.] * 3}, index=R.columns)
    legacy = model.backtest(R, inst, model.TrendConfig())
    explicit = model.backtest(R, inst, model.TrendConfig(enforce_buffered_cap=False))
    pd.testing.assert_frame_equal(legacy["weights"], explicit["weights"])
    fixed = model.backtest(R, inst, model.TrendConfig(max_leverage=.5, enforce_buffered_cap=True))
    assert (fixed["weights"].abs().sum(axis=1) <= .5 + 1e-12).all()
