"""Synthetic tests for `record_id` (lineage) and the brief's constructed `resale_identifier` +
its SHA-256 hash.
"""

import hashlib

import pandas as pd

from hdb_etl.identifier import (
    assign_record_id,
    assign_resale_identifier,
    build_record_id,
    build_resale_identifier_code,
    compute_group_avg_price_digits,
    compute_month_digits,
    compute_town_initial,
    extract_block_digits,
    flag_identifier_collisions,
)


def _row(**overrides):
    row = {
        "month": "2012-01",
        "town": "ANG MO KIO",
        "flat_type": "2 ROOM",
        "block": "19",
        "street_name": "SOME AVE",
        "storey_range": "01 TO 03",
        "floor_area_sqm": 45.0,
        "flat_model": "IMPROVED",
        "lease_commence_date": 1985,
        "resale_price": 230000,
        "source_file": "sample.csv",
        "source_row_number": 1,
    }
    row.update(overrides)
    return row


def test_record_id_is_deterministic_and_lineage_based() -> None:
    assert build_record_id("sample.csv", 42) == "sample.csv#42"


def test_assign_record_id() -> None:
    df = pd.DataFrame([_row(), _row(source_row_number=2)])
    result = assign_record_id(df)
    assert result["record_id"].tolist() == ["sample.csv#1", "sample.csv#2"]


def test_extract_block_digits_pads_short_block() -> None:
    # brief's own example: block "19" -> "019"
    assert extract_block_digits("19") == "019"


def test_extract_block_digits_takes_first_three_after_stripping_non_digits() -> None:
    assert extract_block_digits("119A") == "119"
    assert extract_block_digits("1A2B3C4") == "123"


def test_extract_block_digits_handles_no_digits() -> None:
    assert extract_block_digits("") == "000"
    assert extract_block_digits(None) == "000"


def test_compute_month_digits() -> None:
    assert compute_month_digits("2012-01") == "01"
    assert compute_month_digits("2016-12") == "12"


def test_compute_town_initial() -> None:
    assert compute_town_initial("ANG MO KIO") == "A"
    assert compute_town_initial("BEDOK") == "B"


def test_compute_group_avg_price_digits_matches_worked_example() -> None:
    # brief's own worked example: Ang Mo Kio, 2 Room, average $230,000 -> "23"
    df = pd.DataFrame([_row(resale_price=220000), _row(resale_price=240000, source_row_number=2)])
    digits = compute_group_avg_price_digits(df)
    assert digits.tolist() == ["23", "23"]


def test_build_resale_identifier_code_matches_worked_example() -> None:
    # S + block(019) + avg-price(23) + month(01) + town-initial(A)
    code = build_resale_identifier_code(block="19", avg_price_digits="23", month="2012-01", town="ANG MO KIO")
    assert code == "S0192301A"


def test_assign_resale_identifier_builds_code_and_sha256_hash() -> None:
    df = pd.DataFrame([_row(resale_price=220000), _row(resale_price=240000, source_row_number=2)])

    result = assign_resale_identifier(df)

    assert (result["resale_identifier"] == "S0192301A").all()
    expected_hash = hashlib.sha256("S0192301A".encode("utf-8")).hexdigest()
    assert (result["resale_identifier_hash"] == expected_hash).all()
    assert result["resale_identifier_hash"].str.len().eq(64).all()


def test_assign_resale_identifier_differs_when_block_differs() -> None:
    df = pd.DataFrame([_row(block="19"), _row(block="20", source_row_number=2)])

    result = assign_resale_identifier(df)

    assert result["resale_identifier"].nunique() == 2
    assert result["resale_identifier_hash"].nunique() == 2


def test_collision_is_flagged_for_two_rows_sharing_the_constructed_code() -> None:
    # engineered: same block/month/town/flat_type (so same code) but different street_name/price --
    # the code is deliberately coarse, so this is an expected, not an erroneous, collision.
    df = pd.DataFrame(
        [
            _row(street_name="AVE 1", resale_price=220000),
            _row(street_name="AVE 2", resale_price=240000, source_row_number=2),
        ]
    )
    df = assign_record_id(df)
    df = assign_resale_identifier(df)

    result = flag_identifier_collisions(df)

    assert result["resale_identifier_collision"].tolist() == [True, True]
    assert result["record_id"].nunique() == 2  # still uniquely traceable despite the collision


def test_no_collision_when_block_differs() -> None:
    df = pd.DataFrame([_row(block="19"), _row(block="20", source_row_number=2)])
    df = assign_resale_identifier(df)

    result = flag_identifier_collisions(df)

    assert result["resale_identifier_collision"].tolist() == [False, False]
