"""Synthetic tests for schema union and source lineage."""

from pathlib import Path

import pandas as pd

from hdb_etl.schema import build_master_dataset, union_columns


def test_union_columns_preserves_first_seen_order() -> None:
    df_a = pd.DataFrame(columns=["month", "town", "resale_price"])
    df_b = pd.DataFrame(columns=["month", "town", "remaining_lease", "resale_price"])

    result = union_columns([df_a, df_b])

    assert result == ["month", "town", "resale_price", "remaining_lease"]


def test_build_master_dataset_unions_schema_and_adds_lineage() -> None:
    df_no_lease = pd.DataFrame(
        {"month": ["2012-01"], "town": ["ANG MO KIO"], "resale_price": ["300000"]}
    )
    df_with_lease = pd.DataFrame(
        {
            "month": ["2015-01", "2015-02"],
            "town": ["BEDOK", "BEDOK"],
            "remaining_lease": ["70", "69"],
            "resale_price": ["400000", "410000"],
        }
    )
    fake_paths = [Path("2000_2012.csv"), Path("2015_2016.csv")]
    frames = {fake_paths[0]: df_no_lease, fake_paths[1]: df_with_lease}

    master = build_master_dataset(fake_paths, reader=lambda p: frames[p])

    assert set(master.columns) >= {"month", "town", "resale_price", "remaining_lease", "source_file", "source_row_number"}
    assert len(master) == 3
    # the file lacking remaining_lease contributes NaN, not a blank string
    first_row = master.iloc[0]
    assert first_row["source_file"] == "2000_2012.csv"
    assert first_row["source_row_number"] == 1
    assert pd.isna(first_row["remaining_lease"])
    # source_row_number restarts per file and is 1-indexed
    assert master.iloc[1]["source_row_number"] == 1
    assert master.iloc[2]["source_row_number"] == 2
    assert master.iloc[2]["source_file"] == "2015_2016.csv"
