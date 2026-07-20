"""Synthetic tests for structural (not category-list-based) text normalization."""

import pandas as pd

from hdb_etl.normalize import normalize_categoricals, normalize_text


def test_normalize_text_unifies_case_and_hyphen_space_variants() -> None:
    assert normalize_text("MULTI GENERATION") == "MULTI GENERATION"
    assert normalize_text("MULTI-GENERATION") == "MULTI GENERATION"
    assert normalize_text("Multi-Generation") == "MULTI GENERATION"
    assert normalize_text("  Improved  ") == "IMPROVED"
    assert normalize_text("IMPROVED-MAISONETTE") == "IMPROVED MAISONETTE"
    assert normalize_text("Improved-Maisonette") == "IMPROVED MAISONETTE"


def test_normalize_text_passes_through_non_strings() -> None:
    assert normalize_text(None) is None
    assert pd.isna(normalize_text(float("nan")))


def test_normalize_categoricals_preserves_raw_value() -> None:
    df = pd.DataFrame({"flat_type": ["MULTI-GENERATION", "3 ROOM"], "resale_price": ["1", "2"]})

    result = normalize_categoricals(df, ["flat_type"])

    assert result["flat_type"].tolist() == ["MULTI GENERATION", "3 ROOM"]
    assert result["flat_type_raw"].tolist() == ["MULTI-GENERATION", "3 ROOM"]
    # untouched column stays as-is
    assert result["resale_price"].tolist() == ["1", "2"]


def test_normalize_categoricals_skips_absent_columns() -> None:
    df = pd.DataFrame({"town": ["ANG MO KIO"]})

    result = normalize_categoricals(df, ["town", "remaining_lease"])

    assert "remaining_lease" not in result.columns
    assert "remaining_lease_raw" not in result.columns
