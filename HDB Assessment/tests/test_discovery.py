"""Synthetic tests for programmatic source-file discovery."""

from pathlib import Path

import pytest

from hdb_etl.discovery import find_source_files


def test_discovers_csv_files_sorted(tmp_path: Path) -> None:
    (tmp_path / "b_file.csv").write_text("month,town\n2020-01,X\n")
    (tmp_path / "a_file.csv").write_text("month,town\n2020-01,X\n")
    (tmp_path / "notes.txt").write_text("ignore me")

    files = find_source_files(tmp_path)

    assert [f.name for f in files] == ["a_file.csv", "b_file.csv"]


def test_raises_when_directory_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        find_source_files(missing)


def test_raises_when_no_csv_files(tmp_path: Path) -> None:
    (tmp_path / "readme.md").write_text("no csvs here")
    with pytest.raises(FileNotFoundError):
        find_source_files(tmp_path)
