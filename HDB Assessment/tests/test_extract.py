"""Synthetic tests for byte-for-byte raw copy and string-safe CSV reading."""

from pathlib import Path

import pytest

from hdb_etl.extract import compute_checksum, copy_raw_file, read_source_csv


def test_copy_raw_file_is_byte_identical(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = source_dir / "sample.csv"
    source.write_text("month,block\n2020-01,101A\n")

    dest_dir = tmp_path / "raw_copy"
    lineage = copy_raw_file(source, dest_dir)

    dest = Path(lineage["raw_copy_path"])
    assert dest.read_bytes() == source.read_bytes()
    assert lineage["sha256"] == compute_checksum(source)
    assert lineage["source_file"] == "sample.csv"


def test_copy_raw_file_never_touches_source(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = source_dir / "sample.csv"
    original_bytes = b"month,block\n2020-01,101A\n"
    source.write_bytes(original_bytes)

    copy_raw_file(source, tmp_path / "raw_copy")

    assert source.read_bytes() == original_bytes


def test_read_source_csv_preserves_block_as_string(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("month,block,floor_area_sqm\n2020-01,101A,60.3\n2020-02,007,45\n")

    df = read_source_csv(path)

    assert df["block"].tolist() == ["101A", "007"]
    assert df["floor_area_sqm"].tolist() == ["60.3", "45"]


def test_read_source_csv_blank_cell_is_empty_string_not_nan(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("month,town\n2020-01,\n")

    df = read_source_csv(path)

    assert df["town"].iloc[0] == ""
    assert not df["town"].isna().iloc[0]
