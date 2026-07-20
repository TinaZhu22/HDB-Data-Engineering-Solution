"""End-to-end integration test against a tiny synthetic `ResaleFlatPrices/`-shaped temp dir.

Exercises the full `pipeline.run()` — discovery through all 5 output groups plus the manifest —
without touching the real dataset, per the "never modify source data to manufacture edge cases"
rule (an engineered duplicate and an engineered validation failure are built into the synthetic
CSV instead).
"""

from datetime import date
from pathlib import Path

from hdb_etl.config import Config
from hdb_etl.pipeline import run

_HEADER = "month,town,flat_type,block,street_name,storey_range,floor_area_sqm,flat_model,lease_commence_date,resale_price\n"

_ROWS = [
    # duplicate business key (all columns but price) with row 2 -- lower price, gets discarded
    "2012-01,ANG MO KIO,2 ROOM,19,AVE 1,01 TO 03,45,IMPROVED,1980,220000\n",
    # winner of the duplicate pair -- higher price, gets kept
    "2012-01,ANG MO KIO,2 ROOM,19,AVE 1,01 TO 03,45,IMPROVED,1980,240000\n",
    # unique, valid row
    "2012-01,BEDOK,3 ROOM,101,AVE 2,04 TO 06,70,NEW GENERATION,1985,300000\n",
    # invalid: non-positive floor area -> hard-rejected by validate.py
    "2012-01,BEDOK,3 ROOM,102,AVE 3,04 TO 06,0,NEW GENERATION,1985,300000\n",
]


def _write_source_csv(raw_data_dir: Path) -> Path:
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    path = raw_data_dir / "sample_resale_prices.csv"
    path.write_text(_HEADER + "".join(_ROWS))
    return path


def test_pipeline_run_produces_all_five_output_groups_with_reconciling_counts(tmp_path: Path) -> None:
    config = Config(project_root=tmp_path, as_of_date=date(2026, 1, 1))
    source_path = _write_source_csv(config.raw_data_dir)
    original_bytes = source_path.read_bytes()

    result = run(config)

    # Raw: byte-for-byte copy, source untouched
    assert source_path.read_bytes() == original_bytes
    raw_copy = config.raw_dir / "sample_resale_prices.csv"
    assert raw_copy.read_bytes() == original_bytes

    # 4 input rows: 1 rejected by validation (floor_area_sqm=0), 1 discarded as the lower-price
    # duplicate, 2 make it into Cleaned.
    assert len(result.cleaned) == 2
    assert len(result.failed) == 2
    assert result.cleaned["resale_price"].tolist() == [240000, 300000]

    # Transformed/Hashed are both derived from Cleaned and share its row count.
    assert len(result.transformed) == len(result.cleaned)
    assert len(result.hashed) == len(result.cleaned)
    assert "resale_identifier" in result.transformed.columns
    assert "resale_identifier" not in result.hashed.columns
    assert "resale_identifier_hash" in result.hashed.columns
    assert "resale_identifier_hash" not in result.transformed.columns

    # Every output file was actually written.
    assert result.cleaned_path.exists()
    assert result.transformed_path.exists()
    assert result.hashed_path.exists()
    assert result.failed_path.exists()
    assert result.manifest_path.exists()

    # Manifest reconciliation: nothing silently dropped at either boundary.
    manifest = result.manifest
    assert manifest["target_period_row_count"] == 4
    assert manifest["accepted_row_count"] == 3
    assert manifest["rejected_row_count"] == 1
    assert manifest["duplicate_discarded_row_count"] == 1
    assert manifest["cleaned_row_count"] == 2
    assert manifest["failed_row_count"] == 2
    assert manifest["reconciliation_validation_ok"] is True
    assert manifest["reconciliation_duplicates_ok"] is True
    assert manifest["reconciliation_ok"] is True
    assert manifest["as_of_date"] == "2026-01-01"
