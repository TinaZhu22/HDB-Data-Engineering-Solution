"""Builds and writes the run manifest.

Every run records its execution date, the as-of date used for remaining lease, per-file input row
counts, and the validation/duplicate/anomaly/collision counts, plus two reconciliation checks — so
you can tell a run's outcome, and confirm nothing got silently dropped, without re-running it.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from hdb_etl.config import Config
from hdb_etl.profiling import Profile

logger = logging.getLogger(__name__)


def count_delimited_reason_codes(series: pd.Series) -> Dict[str, int]:
    """Count how often each `;`-delimited reason code shows up across a Series of code strings."""
    counts: Dict[str, int] = {}
    for value in series:
        if not value:
            continue
        for code in value.split(";"):
            counts[code] = counts.get(code, 0) + 1
    return dict(sorted(counts.items()))


def build_manifest(
    config: Config,
    as_of_date: date,
    raw_file_lineage: List[Dict[str, object]],
    input_row_counts_by_file: Dict[str, int],
    out_of_period_excluded_rows: int,
    target_period_row_count: int,
    validated_df: pd.DataFrame,
    profile: Profile,
    duplicate_discards_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    hashed_df: pd.DataFrame,
    failed_df: pd.DataFrame,
    run_timestamp: Optional[datetime] = None,
) -> Dict[str, object]:
    """Put together the full run manifest from every pipeline stage's output.

    `validated_df` covers every target-period record, accepted and rejected, and is where the
    validation counts come from. `duplicate_discards_df`/`cleaned_df`/`hashed_df`/`failed_df` are
    the later stage outputs, supplying the duplicate, anomaly, identifier-collision, and Failed
    counts respectively.
    """
    ts = run_timestamp or datetime.now(timezone.utc)

    is_rejected = validated_df["is_rejected"]
    accepted_count = int((~is_rejected).sum())
    rejected_count = int(is_rejected.sum())

    duplicate_discarded_row_count = len(duplicate_discards_df)
    cleaned_row_count = len(cleaned_df)
    failed_row_count = len(failed_df)

    manifest: Dict[str, object] = {
        "run_timestamp_utc": ts.isoformat(),
        "as_of_date": as_of_date.isoformat(),
        "period_start": config.period_start,
        "period_end": config.period_end,
        "lease_term_years_assumption": config.lease_term_years,
        "iqr_multiplier": config.iqr_multiplier,
        "source_files": raw_file_lineage,
        "input_row_counts_by_file": input_row_counts_by_file,
        "total_input_rows": sum(input_row_counts_by_file.values()),
        "out_of_period_excluded_rows": out_of_period_excluded_rows,
        "target_period_row_count": target_period_row_count,
        "accepted_row_count": accepted_count,
        "rejected_row_count": rejected_count,
        "validation_reason_code_counts": count_delimited_reason_codes(
            validated_df.loc[is_rejected, "validation_reject_reasons"]
        ),
        "duplicate_discarded_row_count": duplicate_discarded_row_count,
        "duplicate_discard_reason_counts": count_delimited_reason_codes(
            duplicate_discards_df["validation_reject_reasons"]
        )
        if duplicate_discarded_row_count and "validation_reject_reasons" in duplicate_discards_df.columns
        else {},
        "cleaned_row_count": cleaned_row_count,
        "failed_row_count": failed_row_count,
        "profile": profile.as_manifest_dict(),
    }

    if "duplicate_flag" in cleaned_df.columns:
        manifest["duplicate_row_count"] = int(cleaned_df["duplicate_flag"].sum())
        manifest["duplicate_exact_row_count"] = int(cleaned_df["duplicate_exact_flag"].sum())
        manifest["duplicate_group_count"] = int(cleaned_df["duplicate_group_id"].nunique(dropna=True))

    if "has_anomaly" in cleaned_df.columns:
        manifest["anomaly_row_count"] = int(cleaned_df["has_anomaly"].sum())
        manifest["anomaly_reason_code_counts"] = count_delimited_reason_codes(
            cleaned_df.loc[cleaned_df["has_anomaly"], "anomaly_reason_codes"]
        )

    if "resale_identifier_collision" in hashed_df.columns:
        manifest["identifier_collision_row_count"] = int(
            hashed_df["resale_identifier_collision"].sum()
        )

    reconciliation_validation_ok = accepted_count + rejected_count == target_period_row_count
    reconciliation_duplicates_ok = (
        cleaned_row_count + duplicate_discarded_row_count == accepted_count
    )
    manifest["reconciliation_validation_ok"] = reconciliation_validation_ok
    manifest["reconciliation_duplicates_ok"] = reconciliation_duplicates_ok
    manifest["reconciliation_ok"] = reconciliation_validation_ok and reconciliation_duplicates_ok
    if not reconciliation_validation_ok:
        logger.error(
            "Manifest reconciliation FAILED: accepted(%d) + rejected(%d) != target_period_row_count(%d)",
            accepted_count, rejected_count, target_period_row_count,
        )
    if not reconciliation_duplicates_ok:
        logger.error(
            "Manifest reconciliation FAILED: cleaned(%d) + duplicate_discarded(%d) != accepted(%d)",
            cleaned_row_count, duplicate_discarded_row_count, accepted_count,
        )

    return manifest


def write_manifest(manifest: Dict[str, object], manifest_dir: Path) -> Path:
    """Write `manifest` out to `manifest_dir/run_manifest_<timestamp>.json` and return the path."""
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    ts_raw = manifest.get("run_timestamp_utc")
    ts = datetime.fromisoformat(ts_raw) if isinstance(ts_raw, str) else datetime.now(timezone.utc)
    filename = f"run_manifest_{ts.strftime('%Y%m%dT%H%M%S%z') or ts.strftime('%Y%m%dT%H%M%S')}.json"

    path = manifest_dir / filename
    path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Wrote run manifest to %s", path)
    return path
