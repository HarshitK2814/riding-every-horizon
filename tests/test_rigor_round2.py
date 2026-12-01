import numpy as np
import pandas as pd
import pytest
from trend.v3.rigor import map_events, sector_risk


def test_release_decision_execution_strict_and_dst():
    releases = pd.to_datetime(["2024-03-09 00:00", "2024-03-11 00:00"]).tz_localize("America/Chicago")
    decisions = pd.DatetimeIndex([releases[0], releases[0] + pd.Timedelta(hours=1), releases[1], releases[1] + pd.Timedelta(hours=1)])
    executions = decisions + pd.Timedelta(minutes=1)
    mapped = map_events(pd.DataFrame({"event_id": [1, 2], "available_at": releases}), decisions, executions)
    assert (mapped.decision_at > mapped.available_at).all()
    assert (mapped.execution_at > mapped.decision_at).all()
    assert mapped.available_at.iloc[0].hour == 6 and mapped.available_at.iloc[1].hour == 5
    assert mapped.decision_at.iloc[0] == decisions[1]


def test_unavailable_or_ambiguous_times_fail_closed():
    with pytest.raises(ValueError):
        map_events(pd.DataFrame({"event_id": [1], "available_at": ["2024-01-01"]}), pd.DatetimeIndex([], tz="UTC"), pd.DatetimeIndex([], tz="UTC"))
    e = pd.DataFrame({"event_id": [1], "available_at": pd.to_datetime(["2024-01-01"], utc=True)})
    assert pd.isna(map_events(e, pd.DatetimeIndex([], tz="UTC"), pd.DatetimeIndex([], tz="UTC")).decision_at.iloc[0])


def test_risk_covariance_includes_hedges_and_reconciles():
    x = pd.DataFrame({"a": [1., -1., 1., -1.], "b": [-.5, .5, -.5, .5], "c": [0., 0., 0., 0.]}) / 100
    r = sector_risk(x, pd.Series({"a": "A", "b": "B", "c": "C"}))
    assert np.isclose(sum(r["variance_shares"].values()), 1)
    assert r["variance_shares"]["B"] < 0
    assert np.isclose(r["annualized_vol"], x.sum(axis=1).std() * np.sqrt(252))
    with pytest.raises(ValueError):
        sector_risk(x, pd.Series({"a": "A"}))


def test_asof_excludes_future_same_time_and_stale():
    from trend.v3.rigor import asof_inputs
    times = pd.to_datetime(["2024-01-01 10:00Z", "2024-01-02 10:00Z", "2024-01-02 11:00Z"])
    events = pd.DataFrame({"instrument": ["A", "A", "B"], "observed_at": times, "available_at": times, "value": [1, 2, 3]})
    decision = pd.Timestamp("2024-01-02 10:00Z")
    assert asof_inputs(events, decision, pd.Timedelta(days=2)).value.tolist() == [1]
    assert asof_inputs(events, decision, pd.Timedelta(hours=2)).empty
    bad = pd.concat([events, events.iloc[[0]]])
    with pytest.raises(ValueError):
        asof_inputs(bad, decision, pd.Timedelta(days=2))


def test_volatility_regime_is_prior_only():
    from trend.v3.rigor import volatility_regimes
    series = pd.Series([.01, -.01, .02, .1, -.03])
    original = volatility_regimes(series, 2)
    changed = series.copy()
    changed.iloc[3:] = 100
    pd.testing.assert_series_equal(original.prior_vol.iloc[:4], volatility_regimes(changed, 2).prior_vol.iloc[:4])
