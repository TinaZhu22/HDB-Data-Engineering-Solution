"""Synthetic tests for data-driven period filtering, including boundary conditions."""

import pandas as pd

from hdb_etl.filter_period import filter_to_period


def _df(months):
    return pd.DataFrame({"month": months, "value": range(len(months))})


def test_boundary_months_are_inclusive() -> None:
    df = _df(["2011-12", "2012-01", "2016-12", "2017-01"])

    result, excluded = filter_to_period(df, "2012-01", "2016-12")

    assert result["month"].tolist() == ["2012-01", "2016-12"]
    assert excluded == 2


def test_unparseable_month_is_retained_not_dropped() -> None:
    df = _df(["2013-05", "not-a-month", "1999-01"])

    result, excluded = filter_to_period(df, "2012-01", "2016-12")

    # the malformed row is kept for validate.py to explicitly reject, not silently dropped here
    assert "not-a-month" in result["month"].tolist()
    assert "2013-05" in result["month"].tolist()
    assert "1999-01" not in result["month"].tolist()
    assert excluded == 1


def test_all_rows_out_of_period_returns_empty() -> None:
    df = _df(["1990-01", "1995-06"])

    result, excluded = filter_to_period(df, "2012-01", "2016-12")

    assert len(result) == 0
    assert excluded == 2
