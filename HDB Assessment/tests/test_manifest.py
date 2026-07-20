"""Synthetic tests for run manifest assembly and persistence."""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from hdb_etl.config import Config
from hdb_etl.manifest import build_manifest, count_delimited_reason_codes, write_manifest
from hdb_etl.profiling import Profile


def test_count_delimited_reason_codes_counts_across_multi_reason_rows() -> None:
    series = pd.Series(["A;B", "A", "", "B;C"])

    counts = count_delimited_reason_codes(series)

    assert counts == {"A": 2, "B": 2, "C": 1}


def _empty_profile() -> Profile:
    return Profile(categorical_domains={}, statistical_boundaries={})


def test_build_manifest_reports_required_fields(tmp_path: Path) -> None:
    config = Config(project_root=tmp_path)
    validated_df = pd.DataFrame(
        {
            "is_rejected": [False, True],
            "validation_reject_reasons": ["", "RANGE:RESALE_PRICE_INVALID"],
        }
    )
    duplicate_discards_df = pd.DataFrame(
        {"validation_reject_reasons": [], "validation_failure_stages": []}
    )
    cleaned_df = pd.DataFrame(
        {
            "duplicate_flag": [False],
            "duplicate_exact_flag": [False],
            "duplicate_group_id": pd.array([pd.NA], dtype="Int64"),
            "has_anomaly": [False],
            "anomaly_reason_codes": [""],
        }
    )
    hashed_df = pd.DataFrame({"resale_identifier_collision": [False]})
    failed_df = pd.DataFrame({"validation_reject_reasons": ["RANGE:RESALE_PRICE_INVALID"]})

    manifest = build_manifest(
        config=config,
        as_of_date=date(2026, 7, 18),
        raw_file_lineage=[{"source_file": "a.csv", "sha256": "abc"}],
        input_row_counts_by_file={"a.csv": 2},
        out_of_period_excluded_rows=0,
        target_period_row_count=2,
        validated_df=validated_df,
        profile=_empty_profile(),
        duplicate_discards_df=duplicate_discards_df,
        cleaned_df=cleaned_df,
        hashed_df=hashed_df,
        failed_df=failed_df,
        run_timestamp=datetime(2026, 7, 18, tzinfo=timezone.utc),
    )

    assert manifest["as_of_date"] == "2026-07-18"
    assert manifest["accepted_row_count"] == 1
    assert manifest["rejected_row_count"] == 1
    assert manifest["validation_reason_code_counts"] == {"RANGE:RESALE_PRICE_INVALID": 1}
    assert manifest["duplicate_discarded_row_count"] == 0
    assert manifest["cleaned_row_count"] == 1
    assert manifest["failed_row_count"] == 1
    assert manifest["reconciliation_validation_ok"] is True
    assert manifest["reconciliation_duplicates_ok"] is True
    assert manifest["reconciliation_ok"] is True
    assert manifest["run_timestamp_utc"] == "2026-07-18T00:00:00+00:00"


def test_write_manifest_creates_valid_json_file(tmp_path: Path) -> None:
    manifest = {"run_timestamp_utc": "2026-07-18T00:00:00+00:00", "accepted_row_count": 5}

    path = write_manifest(manifest, tmp_path / "manifest_dir")

    assert path.exists()
    assert json.loads(path.read_text()) == manifest
    assert path.parent == tmp_path / "manifest_dir"
