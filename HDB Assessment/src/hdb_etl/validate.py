"""The hard-reject validation rules.

Every rule here checks for something unambiguous — a blank required field, a category nobody's
ever seen, a non-positive measurement, a date that can't be right — and produces one or more
`(stage, reason_code)` pairs. Statistical outliers and duplicate business keys are handled
elsewhere on purpose (see `anomalies.py`/`duplicates.py`): those are flags on records that still
get accepted, not rejections, because an unusual-but-real transaction shouldn't get thrown out.

A record can fail more than one rule at once, and every failure gets recorded, not just the first
one that hits.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import pandas as pd

from hdb_etl.profiling import Profile

logger = logging.getLogger(__name__)

STAGE_SCHEMA = "SCHEMA"
STAGE_DOMAIN = "DOMAIN"
STAGE_RANGE = "RANGE"
STAGE_CONSISTENCY = "CONSISTENCY"

#: Columns every file has and that should never be blank.
REQUIRED_STRING_COLUMNS = (
    "month",
    "town",
    "flat_type",
    "block",
    "street_name",
    "storey_range",
    "flat_model",
)

#: Categorical columns we check against the profiled domain.
DOMAIN_CHECKED_COLUMNS = ("town", "flat_type", "flat_model", "storey_range")

REASON_MONTH_UNPARSEABLE = "MONTH_UNPARSEABLE"
REASON_REQUIRED_FIELD_BLANK = "REQUIRED_FIELD_BLANK"
REASON_DOMAIN_UNKNOWN = "DOMAIN_UNKNOWN"
REASON_FLOOR_AREA_INVALID = "FLOOR_AREA_INVALID"
REASON_RESALE_PRICE_INVALID = "RESALE_PRICE_INVALID"
REASON_LEASE_COMMENCE_DATE_INVALID = "LEASE_COMMENCE_DATE_INVALID"
REASON_LEASE_COMMENCE_AFTER_TRANSACTION = "LEASE_COMMENCE_AFTER_TRANSACTION"

REJECT_REASONS_COL = "validation_reject_reasons"
FAILURE_STAGES_COL = "validation_failure_stages"
IS_REJECTED_COL = "is_rejected"


def _is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def validate(df: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    """Return a copy of `df` with `validation_reject_reasons`, `validation_failure_stages`, and
    `is_rejected` added.

    Assumes `df` has already been through `transform.coerce_numeric_columns` for
    `floor_area_sqm`, `resale_price`, and `lease_commence_date`, and still has the raw `month`
    string.
    """
    result = df.copy()
    n = len(result)
    failures: Dict[int, List[str]] = {i: [] for i in range(n)}
    positions = pd.RangeIndex(n)

    def record(mask: pd.Series, stage: str, reason: str) -> None:
        for pos in positions[mask.to_numpy()]:
            failures[pos].append(f"{stage}:{reason}")

    # --- SCHEMA stage: required fields must be present and non-blank ---
    for col in REQUIRED_STRING_COLUMNS:
        if col not in result.columns:
            continue
        blank_mask = _is_blank(result[col])
        record(blank_mask, STAGE_SCHEMA, f"{REASON_REQUIRED_FIELD_BLANK}:{col}")

    month_parsed = pd.to_datetime(result["month"], format="%Y-%m", errors="coerce")
    record(month_parsed.isna(), STAGE_SCHEMA, REASON_MONTH_UNPARSEABLE)

    # --- DOMAIN stage: categorical values must be within the derived reference domain ---
    for col in DOMAIN_CHECKED_COLUMNS:
        if col not in result.columns or col not in profile.categorical_domains:
            continue
        domain = profile.categorical_domains[col]
        non_blank = ~_is_blank(result[col])
        unknown_mask = non_blank & ~result[col].isin(domain)
        record(unknown_mask, STAGE_DOMAIN, f"{REASON_DOMAIN_UNKNOWN}:{col}")

    # --- RANGE stage: numeric fields must parse and be plausible ---
    floor_area = pd.to_numeric(result["floor_area_sqm"], errors="coerce")
    record(floor_area.isna() | (floor_area <= 0), STAGE_RANGE, REASON_FLOOR_AREA_INVALID)

    resale_price = pd.to_numeric(result["resale_price"], errors="coerce")
    record(resale_price.isna() | (resale_price <= 0), STAGE_RANGE, REASON_RESALE_PRICE_INVALID)

    lease_commence = pd.to_numeric(result["lease_commence_date"], errors="coerce")
    record(lease_commence.isna(), STAGE_RANGE, REASON_LEASE_COMMENCE_DATE_INVALID)

    # --- CONSISTENCY stage: cross-field checks (only where both values parsed) ---
    txn_year = month_parsed.dt.year
    both_parsed = month_parsed.notna() & lease_commence.notna()
    after_txn = both_parsed & (lease_commence > txn_year)
    record(after_txn, STAGE_CONSISTENCY, REASON_LEASE_COMMENCE_AFTER_TRANSACTION)

    reject_reasons = [failures[i] for i in range(n)]
    result[REJECT_REASONS_COL] = [";".join(r) for r in reject_reasons]
    result[FAILURE_STAGES_COL] = [
        ";".join(sorted({r.split(":", 1)[0] for r in reasons})) for reasons in reject_reasons
    ]
    result[IS_REJECTED_COL] = [len(r) > 0 for r in reject_reasons]

    n_rejected = int(result[IS_REJECTED_COL].sum())
    logger.info("Validation complete: %d/%d records rejected", n_rejected, n)
    return result
