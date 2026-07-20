"""Synthetic tests for business-key duplicate resolution (higher price kept, lower discarded)."""

import pandas as pd

from hdb_etl.duplicates import resolve_duplicates


def _row(**overrides):
    row = {
        "month": "2013-05",
        "town": "ANG MO KIO",
        "flat_type": "3 ROOM",
        "block": "101",
        "street_name": "SOME AVE",
        "storey_range": "01 TO 03",
        "floor_area_sqm": 70.0,
        "flat_model": "IMPROVED",
        "lease_commence_date": 1985,
        "remaining_lease": None,
        "resale_price": 350000,
        "source_file": "sample.csv",
        "source_row_number": 1,
        "record_id": "sample.csv#1",
    }
    row.update(overrides)
    return row


def test_unique_rows_are_kept_and_not_flagged() -> None:
    df = pd.DataFrame([_row(block="101"), _row(block="102", source_row_number=2, record_id="sample.csv#2")])

    kept, discarded = resolve_duplicates(df)

    assert len(discarded) == 0
    assert kept["duplicate_flag"].tolist() == [False, False]
    assert kept["duplicate_group_id"].isna().all()


def test_same_business_key_different_price_keeps_higher_discards_lower() -> None:
    df = pd.DataFrame(
        [
            _row(resale_price=350000, source_row_number=1, record_id="sample.csv#1"),
            _row(resale_price=360000, source_row_number=2, record_id="sample.csv#2"),
        ]
    )

    kept, discarded = resolve_duplicates(df)

    assert len(kept) == 1
    assert kept["resale_price"].iloc[0] == 360000
    assert kept["duplicate_flag"].iloc[0] == True  # noqa: E712
    assert kept["duplicate_exact_flag"].iloc[0] == False  # noqa: E712

    assert len(discarded) == 1
    assert discarded["resale_price"].iloc[0] == 350000
    assert discarded["validation_failure_stages"].iloc[0] == "DUPLICATE"
    assert discarded["validation_reject_reasons"].iloc[0] == "DUPLICATE:DUPLICATE_LOWER_PRICE_DISCARDED"
    assert discarded["is_rejected"].iloc[0] == True  # noqa: E712
    assert discarded["duplicate_kept_record_id"].iloc[0] == "sample.csv#2"


def test_full_duplicate_including_price_breaks_tie_by_lowest_source_row_number() -> None:
    df = pd.DataFrame(
        [
            _row(source_row_number=1, record_id="sample.csv#1"),
            _row(source_row_number=2, record_id="sample.csv#2"),
        ]
    )

    kept, discarded = resolve_duplicates(df)

    assert len(kept) == 1
    assert kept["record_id"].iloc[0] == "sample.csv#1"
    assert kept["duplicate_exact_flag"].iloc[0] == True  # noqa: E712

    assert len(discarded) == 1
    assert discarded["record_id"].iloc[0] == "sample.csv#2"
    assert discarded["validation_reject_reasons"].iloc[0] == "DUPLICATE:DUPLICATE_EXACT_MATCH_DISCARDED"
    assert discarded["duplicate_kept_record_id"].iloc[0] == "sample.csv#1"


def test_no_rows_are_silently_lost() -> None:
    df = pd.DataFrame(
        [
            _row(source_row_number=1, record_id="sample.csv#1"),
            _row(source_row_number=2, record_id="sample.csv#2"),
            _row(block="999", source_row_number=3, record_id="sample.csv#3"),
        ]
    )

    kept, discarded = resolve_duplicates(df)

    assert len(kept) + len(discarded) == len(df)
    assert len(kept) == 2  # one winner from the duplicate pair + the unique row
    assert len(discarded) == 1


def test_uses_raw_column_over_normalized_when_both_present() -> None:
    # two rows differ only in original casing of town; after normalization both are "ANG MO KIO",
    # but the *_raw columns preserve the original spelling and should be used as "original business columns"
    df = pd.DataFrame(
        [
            _row(town="ANG MO KIO", town_raw="Ang Mo Kio", source_row_number=1, record_id="sample.csv#1"),
            _row(town="ANG MO KIO", town_raw="ANG MO KIO", source_row_number=2, record_id="sample.csv#2"),
        ]
    )

    kept, discarded = resolve_duplicates(df)

    # different raw spellings -> not treated as the same original business key
    assert len(discarded) == 0
    assert kept["duplicate_flag"].tolist() == [False, False]
