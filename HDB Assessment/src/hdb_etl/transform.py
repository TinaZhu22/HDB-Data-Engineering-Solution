"""Numeric coercion and the remaining-lease calculation.

HDB leases run 99 years, and remaining lease needs to be worked out as of today — the day the
pipeline runs — rounded down to whole years and months. Not as of the sale date, and not from
whatever `remaining_lease` text happens to sit in the source file (that column, where it exists at
all, is missing from 3 of the 5 files and means "as of the sale date" anyway, a different
question). The source column still comes through the schema union untouched, it's just not what
drives the actual figure here.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_COLUMNS = ("floor_area_sqm", "lease_commence_date", "resale_price")

_YEARS_MONTHS_PATTERN = re.compile(
    r"^\s*(?P<years>\d+)\s*years?(?:\s+(?P<months>\d+)\s*months?)?\s*$",
    re.IGNORECASE,
)


def coerce_numeric_columns(df: pd.DataFrame, columns=NUMERIC_COLUMNS) -> pd.DataFrame:
    """Return a copy of `df` with `columns` parsed to numeric (float), NaN where it won't parse.

    Doesn't raise, doesn't drop anything — just turns bad values into NaN so `validate.py` can
    reject them explicitly with a proper reason code.
    """
    result = df.copy()
    for col in columns:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def parse_remaining_lease_text(value: object) -> Optional[float]:
    """Parse a `remaining_lease` cell into fractional years, or None if it's blank/unparseable.

    Handles both formats that show up in the source data: plain integer years (`"70"`) and free
    text (`"61 years 04 months"`, `"63 years"`, `"62 years 01 month"`). This is really just kept
    around for reference — the real `remaining_lease_years`/`remaining_lease_months` always get
    computed fresh as of today, not pulled from whatever this parses.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None

    plain = pd.to_numeric(text, errors="coerce")
    if pd.notna(plain):
        return float(plain)

    match = _YEARS_MONTHS_PATTERN.match(text)
    if not match:
        return None
    years = int(match.group("years"))
    months = int(match.group("months")) if match.group("months") else 0
    return years + months / 12.0


def compute_remaining_lease_as_of(
    lease_commence_year: Optional[float],
    as_of_date: date,
    lease_term_years: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Work out `(years, months)` remaining on a 99-year lease as of `as_of_date`, rounded down.

    Since the source data only gives a *year* for `lease_commence_date`, this assumes the lease
    starts 1 January of that year — `lease_end = date(lease_commence_year + lease_term_years, 1,
    1)`. Rounding down works the same way you'd calculate someone's age from a birthdate: subtract
    the calendar months, then borrow one back if `as_of_date`'s day-of-month falls past the 1st
    (which `lease_end`'s day always is).

    Returns `(None, None)` if `lease_commence_year` is missing or won't parse.
    """
    if lease_commence_year is None or (
        isinstance(lease_commence_year, float) and np.isnan(lease_commence_year)
    ):
        return (None, None)

    lease_end_year = int(lease_commence_year) + lease_term_years
    total_months = (lease_end_year - as_of_date.year) * 12 + (1 - as_of_date.month)
    if as_of_date.day > 1:
        total_months -= 1

    years, months = divmod(total_months, 12)
    return int(years), int(months)


def add_remaining_lease_as_of_today(
    df: pd.DataFrame,
    lease_term_years: int,
    as_of_date: date,
    lease_commence_col: str = "lease_commence_date",
) -> pd.DataFrame:
    """Add `remaining_lease_years`, `remaining_lease_months`, `lease_end_date`, and
    `remaining_lease_as_of_date` to every row — computed fresh as of `as_of_date` (see
    `compute_remaining_lease_as_of`) regardless of what the source data says.
    """
    result = df.copy()
    lease_commence_year = pd.to_numeric(result[lease_commence_col], errors="coerce")

    computed = lease_commence_year.map(
        lambda y: compute_remaining_lease_as_of(y, as_of_date, lease_term_years)
    )
    result["remaining_lease_years"] = pd.array(
        [c[0] for c in computed], dtype="Int64"
    )
    result["remaining_lease_months"] = pd.array(
        [c[1] for c in computed], dtype="Int64"
    )
    result["lease_end_date"] = [
        date(int(y) + lease_term_years, 1, 1).isoformat() if pd.notna(y) else pd.NA
        for y in lease_commence_year
    ]
    result["remaining_lease_as_of_date"] = as_of_date.isoformat()

    n_missing = int(lease_commence_year.isna().sum())
    if n_missing:
        logger.warning(
            "%d record(s) have an unparseable lease_commence_date; remaining_lease left null",
            n_missing,
        )
    logger.info(
        "Computed remaining lease as of %s for %d rows (%d-year lease term)",
        as_of_date.isoformat(), len(result), lease_term_years,
    )
    return result
