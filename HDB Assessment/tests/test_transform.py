"""Synthetic tests for numeric coercion and remaining-lease computation/parsing."""

from datetime import date

import pandas as pd

from hdb_etl.transform import (
    add_remaining_lease_as_of_today,
    coerce_numeric_columns,
    compute_remaining_lease_as_of,
    parse_remaining_lease_text,
)


def test_coerce_numeric_columns_leaves_bad_values_as_nan_not_raising() -> None:
    df = pd.DataFrame({"floor_area_sqm": ["60.3", "not-a-number"], "resale_price": ["300000", "400000"]})

    result = coerce_numeric_columns(df, columns=["floor_area_sqm", "resale_price"])

    assert result["floor_area_sqm"].tolist()[0] == 60.3
    assert pd.isna(result["floor_area_sqm"].tolist()[1])


def test_parse_remaining_lease_text_handles_both_observed_formats() -> None:
    assert parse_remaining_lease_text("70") == 70.0
    assert parse_remaining_lease_text("61 years 04 months") == 61 + 4 / 12
    assert parse_remaining_lease_text("63 years") == 63.0
    assert parse_remaining_lease_text("62 years 01 month") == 62 + 1 / 12
    assert parse_remaining_lease_text(None) is None
    assert parse_remaining_lease_text("") is None
    assert parse_remaining_lease_text("garbage") is None


def test_compute_remaining_lease_as_of_no_borrow_on_exact_anniversary() -> None:
    # lease commences 1980 -> ends 2079-01-01 (99-year term); as_of is exactly that many years
    # earlier, on the 1st, so no month should be borrowed.
    years, months = compute_remaining_lease_as_of(1980, date(2026, 1, 1), lease_term_years=99)
    assert (years, months) == (53, 0)


def test_compute_remaining_lease_as_of_borrows_a_month_mid_month() -> None:
    # as_of falls after the 1st of the month, so one month is borrowed from the year count.
    years, months = compute_remaining_lease_as_of(1980, date(2026, 7, 18), lease_term_years=99)
    assert (years, months) == (52, 5)


def test_compute_remaining_lease_as_of_returns_none_for_missing_commence_year() -> None:
    assert compute_remaining_lease_as_of(None, date(2026, 7, 18), lease_term_years=99) == (None, None)
    assert compute_remaining_lease_as_of(float("nan"), date(2026, 7, 18), lease_term_years=99) == (
        None,
        None,
    )


def test_add_remaining_lease_as_of_today_adds_expected_columns() -> None:
    df = pd.DataFrame({"lease_commence_date": ["1980", "not-a-year"]})
    as_of = date(2026, 1, 1)

    result = add_remaining_lease_as_of_today(df, lease_term_years=99, as_of_date=as_of)

    assert result["remaining_lease_years"].iloc[0] == 53
    assert result["remaining_lease_months"].iloc[0] == 0
    assert result["lease_end_date"].iloc[0] == "2079-01-01"
    assert (result["remaining_lease_as_of_date"] == "2026-01-01").all()

    assert pd.isna(result["remaining_lease_years"].iloc[1])
    assert pd.isna(result["remaining_lease_months"].iloc[1])
    assert pd.isna(result["lease_end_date"].iloc[1])


def test_add_remaining_lease_as_of_today_ignores_any_provided_source_column() -> None:
    # per the brief, remaining lease is always recomputed as-of-today, never taken from the
    # source `remaining_lease` column (which -- where it exists at all -- means "as of the sale
    # date," a different question).
    df = pd.DataFrame({"lease_commence_date": ["1980"], "remaining_lease": ["1"]})
    as_of = date(2026, 1, 1)

    result = add_remaining_lease_as_of_today(df, lease_term_years=99, as_of_date=as_of)

    assert result["remaining_lease_years"].iloc[0] == 53
    assert result["remaining_lease"].iloc[0] == "1"  # original source attribute untouched
