"""Filters rows down to the required transaction period.

This works purely off the `month` column's actual values, never off which source file a row came
from — every file gets read in full regardless of what its name implies, and it's the month value
on each row that decides whether it stays.
"""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)

MONTH_COL = "month"


def filter_to_period(
    df: pd.DataFrame,
    period_start: str,
    period_end: str,
) -> Tuple[pd.DataFrame, int]:
    """Return `(rows in [period_start, period_end] inclusive, count excluded as out-of-period)`.

    Rows whose `month` won't parse as `YYYY-MM` get kept here, not dropped — there's no way to tell
    if a malformed month is in-period or not, so it gets passed downstream for `validate.py` to
    reject explicitly with a reason code, rather than just disappearing at this stage.
    """
    parsed = pd.to_datetime(df[MONTH_COL], format="%Y-%m", errors="coerce")
    start = pd.to_datetime(period_start, format="%Y-%m")
    end = pd.to_datetime(period_end, format="%Y-%m")

    unparseable = parsed.isna()
    in_period = (parsed >= start) & (parsed <= end)
    keep_mask = in_period | unparseable

    result = df.loc[keep_mask].copy()
    excluded_count = int((~keep_mask).sum())

    logger.info(
        "Period filter [%s..%s]: kept %d rows (%d unparseable month values retained for rejection), "
        "excluded %d rows as out-of-period",
        period_start,
        period_end,
        len(result),
        int(unparseable.sum()),
        excluded_count,
    )
    return result, excluded_count
