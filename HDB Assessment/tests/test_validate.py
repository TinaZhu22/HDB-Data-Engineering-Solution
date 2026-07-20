"""Synthetic tests for the validation rule engine.

Every scenario here is constructed data, not sourced from the real dataset, per the requirement to
cover validation scenarios that may not occur in the actual dataset (and to never modify real
source data to manufacture invalid cases).
"""

import pandas as pd

from hdb_etl.profiling import Profile, StatisticalBoundary
from hdb_etl.validate import validate


def _profile() -> Profile:
    return Profile(
        categorical_domains={
            "town": frozenset({"ANG MO KIO", "BEDOK"}),
            "flat_type": frozenset({"3 ROOM", "4 ROOM"}),
            "flat_model": frozenset({"IMPROVED", "MODEL A"}),
            "storey_range": frozenset({"01 TO 03", "04 TO 06"}),
        },
        statistical_boundaries={
            "resale_price": StatisticalBoundary(q1=300000, q3=500000, iqr=200000, lower_bound=0, upper_bound=800000),
            "floor_area_sqm": StatisticalBoundary(q1=60, q3=100, iqr=40, lower_bound=0, upper_bound=160),
        },
    )


def _valid_row(**overrides) -> dict:
    row = {
        "month": "2013-05",
        "town": "ANG MO KIO",
        "flat_type": "3 ROOM",
        "block": "101A",
        "street_name": "SOME AVE",
        "storey_range": "01 TO 03",
        "floor_area_sqm": "70",
        "flat_model": "IMPROVED",
        "lease_commence_date": "1985",
        "resale_price": "350000",
    }
    row.update(overrides)
    return row


def test_valid_record_is_accepted() -> None:
    df = pd.DataFrame([_valid_row()])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == False  # noqa: E712
    assert result["validation_reject_reasons"].iloc[0] == ""


def test_blank_required_field_is_rejected_with_reason_code() -> None:
    df = pd.DataFrame([_valid_row(town="")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "SCHEMA:REQUIRED_FIELD_BLANK:town" in result["validation_reject_reasons"].iloc[0]


def test_unparseable_month_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(month="not-a-month")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "SCHEMA:MONTH_UNPARSEABLE" in result["validation_reject_reasons"].iloc[0]


def test_unknown_category_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(town="NEVER SEEN TOWN")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "DOMAIN:DOMAIN_UNKNOWN:town" in result["validation_reject_reasons"].iloc[0]


def test_non_positive_price_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(resale_price="0"), _valid_row(resale_price="-100")])

    result = validate(df, _profile())

    assert result["is_rejected"].tolist() == [True, True]
    assert all("RANGE:RESALE_PRICE_INVALID" in r for r in result["validation_reject_reasons"])


def test_non_positive_floor_area_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(floor_area_sqm="0")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "RANGE:FLOOR_AREA_INVALID" in result["validation_reject_reasons"].iloc[0]


def test_non_numeric_lease_commence_date_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(lease_commence_date="nineteen-eighty")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "RANGE:LEASE_COMMENCE_DATE_INVALID" in result["validation_reject_reasons"].iloc[0]


def test_lease_commence_after_transaction_year_is_rejected() -> None:
    df = pd.DataFrame([_valid_row(month="2013-05", lease_commence_date="2020")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == True  # noqa: E712
    assert "CONSISTENCY:LEASE_COMMENCE_AFTER_TRANSACTION" in result["validation_reject_reasons"].iloc[0]


def test_a_record_can_accumulate_multiple_reject_reasons() -> None:
    df = pd.DataFrame([_valid_row(town="", resale_price="-5")])

    result = validate(df, _profile())

    reasons = result["validation_reject_reasons"].iloc[0]
    assert "SCHEMA:REQUIRED_FIELD_BLANK:town" in reasons
    assert "RANGE:RESALE_PRICE_INVALID" in reasons
    stages = result["validation_failure_stages"].iloc[0].split(";")
    assert set(stages) == {"SCHEMA", "RANGE"}


def test_statistical_outlier_is_not_rejected() -> None:
    # far above the profiling upper_bound of 800000, but a plausible real transaction -- flag, don't reject
    df = pd.DataFrame([_valid_row(resale_price="1200000")])

    result = validate(df, _profile())

    assert result["is_rejected"].iloc[0] == False  # noqa: E712
