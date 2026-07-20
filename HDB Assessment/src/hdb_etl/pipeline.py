"""Wires every stage together behind one `run(config)` call.

Order: discover -> raw copy -> read & merge schemas (this is where `record_id` gets assigned) ->
normalize -> filter to period -> profile -> coerce numeric -> validate (accepted/rejected split) ->
resolve duplicates on the accepted rows (kept/discarded split) -> remaining lease as of today ->
anomaly flags -> that's Cleaned -> build the Resale Identifier and hash it -> that's
Transformed/Hashed -> fold validation rejects and duplicate discards together -> that's Failed ->
write all 5 output groups plus the manifest.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List

import pandas as pd

from hdb_etl import (
    anomalies,
    discovery,
    duplicates,
    extract,
    filter_period,
    identifier,
    manifest as manifest_module,
    normalize,
    profiling,
    schema,
    transform,
    validate,
)
from hdb_etl.config import Config

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Set up root logging once — safe to call more than once, from the notebook or a script."""
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


@dataclass(frozen=True)
class PipelineResult:
    """Everything a caller might want out of a run — the entrypoint, the notebook, or a test."""

    cleaned: pd.DataFrame
    transformed: pd.DataFrame
    hashed: pd.DataFrame
    failed: pd.DataFrame
    profile: profiling.Profile
    manifest: Dict[str, object]
    manifest_path: Path
    cleaned_path: Path
    transformed_path: Path
    hashed_path: Path
    failed_path: Path
    raw_copy_paths: List[Path]


def run(config: Config) -> PipelineResult:
    """Run the whole pipeline for one `Config` and return the result."""
    configure_logging()
    as_of_date = config.as_of_date or date.today()
    logger.info(
        "Starting HDB resale pipeline run: period=%s..%s, remaining-lease as of %s",
        config.period_start, config.period_end, as_of_date.isoformat(),
    )

    source_files = discovery.find_source_files(config.raw_data_dir)

    raw_file_lineage: List[Dict[str, object]] = [
        extract.copy_raw_file(path, config.raw_dir) for path in source_files
    ]
    raw_copy_paths = [Path(entry["raw_copy_path"]) for entry in raw_file_lineage]

    per_file_frames = {path: extract.read_source_csv(path) for path in source_files}
    input_row_counts_by_file = {path.name: len(df) for path, df in per_file_frames.items()}

    master = schema.build_master_dataset(source_files, reader=lambda p: per_file_frames[p])
    master = identifier.assign_record_id(master)
    master_normalized = normalize.normalize_categoricals(master, profiling.CATEGORICAL_COLUMNS)

    target_df, out_of_period_excluded_rows = filter_period.filter_to_period(
        master_normalized, config.period_start, config.period_end
    )
    target_period_row_count = len(target_df)

    profile = profiling.build_profile(
        full_master_df_normalized=master_normalized,
        target_period_df_normalized=target_df,
        iqr_multiplier=config.iqr_multiplier,
    )

    target_df = transform.coerce_numeric_columns(target_df)

    validated_df = validate.validate(target_df, profile)
    accepted_df = validated_df.loc[~validated_df[validate.IS_REJECTED_COL]].copy()
    rejected_df = validated_df.loc[validated_df[validate.IS_REJECTED_COL]].copy()

    kept_df, duplicate_discards_df = duplicates.resolve_duplicates(accepted_df)

    kept_df = transform.add_remaining_lease_as_of_today(
        kept_df, lease_term_years=config.lease_term_years, as_of_date=as_of_date
    )
    cleaned_df = anomalies.flag_anomalies(kept_df, profile)

    enriched_df = identifier.assign_resale_identifier(cleaned_df)
    enriched_df = identifier.flag_identifier_collisions(enriched_df)

    transformed_df = enriched_df.drop(columns=[identifier.RESALE_IDENTIFIER_HASH_COL])
    hashed_df = enriched_df.drop(columns=[identifier.RESALE_IDENTIFIER_COL])

    failed_df = pd.concat([rejected_df, duplicate_discards_df], axis=0, ignore_index=True, sort=False)

    config.cleaned_dir.mkdir(parents=True, exist_ok=True)
    config.transformed_dir.mkdir(parents=True, exist_ok=True)
    config.hashed_dir.mkdir(parents=True, exist_ok=True)
    config.failed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = config.cleaned_dir / f"{config.output_basename}.csv"
    transformed_path = config.transformed_dir / f"{config.output_basename}.csv"
    hashed_path = config.hashed_dir / f"{config.output_basename}.csv"
    failed_path = config.failed_dir / f"{config.output_basename}.csv"

    cleaned_df.to_csv(cleaned_path, index=False)
    transformed_df.to_csv(transformed_path, index=False)
    hashed_df.to_csv(hashed_path, index=False)
    failed_df.to_csv(failed_path, index=False)

    logger.info("Wrote %d cleaned rows -> %s", len(cleaned_df), cleaned_path)
    logger.info("Wrote %d transformed rows -> %s", len(transformed_df), transformed_path)
    logger.info("Wrote %d hashed rows -> %s", len(hashed_df), hashed_path)
    logger.info("Wrote %d failed rows -> %s", len(failed_df), failed_path)

    run_manifest = manifest_module.build_manifest(
        config=config,
        as_of_date=as_of_date,
        raw_file_lineage=raw_file_lineage,
        input_row_counts_by_file=input_row_counts_by_file,
        out_of_period_excluded_rows=out_of_period_excluded_rows,
        target_period_row_count=target_period_row_count,
        validated_df=validated_df,
        profile=profile,
        duplicate_discards_df=duplicate_discards_df,
        cleaned_df=cleaned_df,
        hashed_df=hashed_df,
        failed_df=failed_df,
    )
    manifest_path = manifest_module.write_manifest(run_manifest, config.manifest_dir)

    logger.info(
        "Pipeline run complete: %d cleaned, %d failed (%d target-period rows total)",
        len(cleaned_df), len(failed_df), target_period_row_count,
    )

    return PipelineResult(
        cleaned=cleaned_df,
        transformed=transformed_df,
        hashed=hashed_df,
        failed=failed_df,
        profile=profile,
        manifest=run_manifest,
        manifest_path=manifest_path,
        cleaned_path=cleaned_path,
        transformed_path=transformed_path,
        hashed_path=hashed_path,
        failed_path=failed_path,
        raw_copy_paths=raw_copy_paths,
    )


def main() -> None:
    config = Config.from_repo_root()
    run(config)


if __name__ == "__main__":
    main()
