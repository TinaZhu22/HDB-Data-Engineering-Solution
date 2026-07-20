"""Flags statistical outliers — but never rejects them.

A very large Executive flat at the top of the market is unusual, sure, but it's still a real sale.
Actual structural problems (non-positive price/area, a lease commencing after the sale) are handled
as hard rejects over in `validate.py`, not here.
"""

from __future__ import annotations

import logging
from typing import List

import pandas as pd

from hdb_etl.profiling import Profile

logger = logging.getLogger(__name__)

ANOMALY_FLAGS_COL = "anomaly_reason_codes"
HAS_ANOMALY_COL = "has_anomaly"

REASON_BELOW_LOWER_BOUND = "BELOW_LOWER_BOUND"
REASON_ABOVE_UPPER_BOUND = "ABOVE_UPPER_BOUND"


def flag_anomalies(df: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    """Return a copy of `df` with `anomaly_reason_codes` and `has_anomaly` added.

    For every column `profile.statistical_boundaries` covers, anything outside
    `[lower_bound, upper_bound]` gets a `{COLUMN}:{REASON}` code — and a record can pick up more
    than one if it's an outlier on multiple columns.
    """
    result = df.copy()
    n = len(result)
    positions = pd.RangeIndex(n)
    codes: List[List[str]] = [[] for _ in range(n)]

    def record(mask: pd.Series, reason: str) -> None:
        for pos in positions[mask.to_numpy()]:
            codes[pos].append(reason)

    for col, boundary in profile.statistical_boundaries.items():
        if col not in result.columns:
            continue
        numeric = pd.to_numeric(result[col], errors="coerce")
        record(numeric < boundary.lower_bound, f"{col}:{REASON_BELOW_LOWER_BOUND}")
        record(numeric > boundary.upper_bound, f"{col}:{REASON_ABOVE_UPPER_BOUND}")

    result[ANOMALY_FLAGS_COL] = [";".join(c) for c in codes]
    result[HAS_ANOMALY_COL] = [len(c) > 0 for c in codes]

    logger.info("Anomaly detection: %d/%d rows flagged", int(result[HAS_ANOMALY_COL].sum()), n)
    return result
