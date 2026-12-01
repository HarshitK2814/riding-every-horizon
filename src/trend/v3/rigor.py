"""Timestamp gates and ex-post risk attribution; independent of the frozen backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd


def map_events(events: pd.DataFrame, decision_times: pd.DatetimeIndex,
               execution_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Map releases to first strictly later decision and execution, or NaT.

    Events contain unique event_id and timezone-aware available_at. Times must be
    observed or explicitly assumed by the caller; a calendar date is not a release.
    """
    if not {"event_id", "available_at"}.issubset(events.columns) or events.event_id.duplicated().any():
        raise ValueError("event_id must be unique and available_at is required")
    def utc_index(values):
        idx = pd.DatetimeIndex(values)
        if idx.tz is None or idx.hasnans:
            raise ValueError("timestamps must be timezone-aware and nonmissing")
        return idx.tz_convert("UTC")
    available = utc_index(events.available_at)
    decisions = utc_index(decision_times)
    executions = utc_index(execution_times)
    if not decisions.is_monotonic_increasing or not executions.is_monotonic_increasing:
        raise ValueError("decision and execution times must be sorted")
    out = []
    for event_id, release in zip(events.event_id, available):
        i = decisions.searchsorted(release, side="right")
        decision = decisions[i] if i < len(decisions) else pd.NaT
        j = executions.searchsorted(decision, side="right") if not pd.isna(decision) else len(executions)
        execution = executions[j] if j < len(executions) else pd.NaT
        out.append((event_id, release, decision, execution))
    return pd.DataFrame(out, columns=["event_id", "available_at", "decision_at", "execution_at"])


def sector_risk(contributions: pd.DataFrame, sectors: pd.Series) -> dict:
    """Ex-post sector variance contributions, including cross-sector covariance.

    Input is aligned held-position * instrument return, not target weights. Full
    sample covariance is diagnostic only and must never be used as a past signal.
    """
    if contributions.empty or contributions.isna().any().any() or len(contributions) < 2:
        raise ValueError("at least two complete contribution rows required")
    labels = sectors.reindex(contributions.columns)
    if labels.isna().any() or not np.isfinite(contributions.to_numpy()).all():
        raise ValueError("all instruments need sectors and finite contributions")
    grouped = contributions.T.groupby(labels, sort=True).sum().T
    cov = grouped.cov()
    variance = float(cov.to_numpy().sum())
    attribution = cov.sum(axis=1)
    return {"annualized_vol": float(np.sqrt(max(variance, 0) * 252)),
            "variance_shares": (attribution / variance).to_dict() if variance > 0 else {},
            "sector_covariance": cov, "sector_returns": grouped}


def asof_inputs(events: pd.DataFrame, decision_at: pd.Timestamp, max_age: pd.Timedelta) -> pd.DataFrame:
    """Latest released observation per instrument strictly before a decision.

    Reject duplicate instrument/release pairs; omit stale instruments rather than
    silently fill them. observed_at must not be later than available_at.
    """
    required = {"instrument", "observed_at", "available_at", "value"}
    if not required.issubset(events.columns) or events.duplicated(["instrument", "available_at"]).any():
        raise ValueError("missing fields or ambiguous release")
    if events.instrument.isna().any() or events.value.isna().any() or max_age < pd.Timedelta(0):
        raise ValueError("invalid instrument, value or maximum age")
    decision = pd.Timestamp(decision_at)
    if decision.tz is None:
        raise ValueError("decision must be timezone-aware")
    for column in ("observed_at", "available_at"):
        idx = pd.DatetimeIndex(events[column])
        if idx.tz is None or idx.hasnans:
            raise ValueError("timestamps must be timezone-aware and nonmissing")
    if (events.observed_at > events.available_at).any():
        raise ValueError("observation cannot follow release")
    eligible = events[(events.available_at < decision) & (events.available_at >= decision - max_age)]
    return eligible.sort_values("available_at").groupby("instrument", sort=True).tail(1).copy()


def volatility_regimes(returns: pd.Series, window: int = 20) -> pd.DataFrame:
    """Past-only rolling realized volatility known before each return row."""
    if window < 2 or returns.isna().any() or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("finite returns and window >= 2 required")
    vol = returns.shift(1).rolling(window, min_periods=window).std() * np.sqrt(252)
    return pd.DataFrame({"prior_vol": vol})
