"""Synthetic tests for statistical anomaly flagging (flags only, never rejects)."""

import pandas as pd

from hdb_etl.anomalies import flag_anomalies
from hdb_etl.profiling import Profile, StatisticalBoundary


def _profile() -> Profile:
    return Profile(
        categorical_domains={},
        statistical_boundaries={
            "resale_price": StatisticalBoundary(q1=300000, q3=500000, iqr=200000, lower_bound=120000, upper_bound=752000),
        },
    )


def test_price_above_upper_bound_is_flagged() -> None:
    df = pd.DataFrame({"resale_price": [1150000]})

    result = flag_anomalies(df, _profile())

    assert result["has_anomaly"].iloc[0] == True  # noqa: E712
    assert "resale_price:ABOVE_UPPER_BOUND" in result["anomaly_reason_codes"].iloc[0]


def test_price_below_lower_bound_is_flagged() -> None:
    df = pd.DataFrame({"resale_price": [50000]})

    result = flag_anomalies(df, _profile())

    assert result["has_anomaly"].iloc[0] == True  # noqa: E712
    assert "resale_price:BELOW_LOWER_BOUND" in result["anomaly_reason_codes"].iloc[0]


def test_price_within_bounds_is_not_flagged() -> None:
    df = pd.DataFrame({"resale_price": [400000]})

    result = flag_anomalies(df, _profile())

    assert result["has_anomaly"].iloc[0] == False  # noqa: E712
    assert result["anomaly_reason_codes"].iloc[0] == ""


def test_anomaly_flagging_never_removes_rows() -> None:
    df = pd.DataFrame({"resale_price": [50000, 400000, 1150000]})

    result = flag_anomalies(df, _profile())

    assert len(result) == 3
