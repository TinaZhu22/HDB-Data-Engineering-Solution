"""Cleans up categorical text so spelling/formatting variants don't fragment the data.

There's one generic rule here — trim, uppercase, collapse whitespace/hyphen runs to a single space
— and no lookup table of specific category names. It happens to merge variants like
`"MULTI GENERATION"` and `"MULTI-GENERATION"` into the same value, but that's just a side effect of
the general rule, not something hardcoded for that specific case.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, List

import pandas as pd

logger = logging.getLogger(__name__)

RAW_SUFFIX = "_raw"
_SEPARATOR_RUN = re.compile(r"[-\s]+")


def normalize_text(value: object) -> object:
    """Trim, collapse whitespace/hyphen runs to a single space, and uppercase a string.

    Anything that isn't a string — NaN from a schema-absent column, say — passes through as-is.
    """
    if not isinstance(value, str):
        return value
    collapsed = _SEPARATOR_RUN.sub(" ", value.strip())
    return collapsed.upper()


def normalize_categoricals(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Return a copy of `df` with each of `columns` normalized, keeping the original value around
    in a new `{column}_raw` column.
    """
    result = df.copy()
    normalized_cols: List[str] = []
    for col in columns:
        if col not in result.columns:
            continue
        result[f"{col}{RAW_SUFFIX}"] = result[col]
        result[col] = result[col].map(normalize_text)
        normalized_cols.append(col)

    logger.info("Normalized categorical columns: %s", normalized_cols)
    return result
