"""The lineage key, and the constructed Resale Identifier.

Two different identifiers get built here, for two different jobs:

- `record_id`: `(source_file, source_row_number)` turned into a string. Gets assigned right after
  schema union (`assign_record_id`), so it's on accepted rows, validation rejects, and duplicate
  discards alike. Unique per physical row by construction — a lineage key, not a hash.
- `resale_identifier`: the assessment brief's constructed code — `"S" + 3 block digits + 2
  average-price-group digits + 2 month digits + 1 town-initial character"`, 9 characters, built on
  the Cleaned dataset (`assign_resale_identifier`). `resale_identifier_hash` is its SHA-256 digest
  (never `hash()` — not cryptographic, and not stable across process runs anyway).

  This code is coarse by design — it skips `street_name`, `storey_range`, `floor_area_sqm`,
  `flat_model`, and `lease_commence_date` entirely — so two genuinely different sales in the same
  block/month/town/flat_type/price-band can end up with the same code, and the same hash. That gets
  flagged (`resale_identifier_collision`) and counted, not treated as an error; `record_id` is what
  actually keeps every physical row distinguishable.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

RECORD_ID_COL = "record_id"
RESALE_IDENTIFIER_COL = "resale_identifier"
RESALE_IDENTIFIER_HASH_COL = "resale_identifier_hash"
IDENTIFIER_COLLISION_COL = "resale_identifier_collision"

_NON_DIGIT_PATTERN = re.compile(r"\D")


def build_record_id(source_file: str, source_row_number: int) -> str:
    """Build the lineage row identifier. Not a hash — you should be able to read it directly."""
    return f"{source_file}#{source_row_number}"


def assign_record_id(
    df: pd.DataFrame,
    source_file_col: str = "source_file",
    source_row_number_col: str = "source_row_number",
) -> pd.DataFrame:
    """Return a copy of `df` with `record_id` added, built from `(source_file, source_row_number)`."""
    result = df.copy()
    result[RECORD_ID_COL] = [
        build_record_id(sf, srn)
        for sf, srn in zip(result[source_file_col], result[source_row_number_col])
    ]
    return result


def extract_block_digits(block: object) -> str:
    """First 3 digits of `block`, non-digit characters stripped, zero-padded to width 3.

    So `"19"` -> `"019"` (that's the brief's own example — fewer than 3 digits available) and
    `"119A"` -> `"119"`. A block with no digits at all (shouldn't happen in this data) gives
    `"000"`.
    """
    text = "" if block is None else str(block)
    digits = _NON_DIGIT_PATTERN.sub("", text)
    return digits[:3].zfill(3)


def compute_month_digits(month: object) -> str:
    """The `MM` part of a `"YYYY-MM"` month string — `"2012-01"` -> `"01"`."""
    text = "" if month is None else str(month).strip()
    parts = text.split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return parts[1].zfill(2)
    logger.warning("Unparseable month %r for identifier construction; using '00'", month)
    return "00"


def compute_town_initial(town: object) -> str:
    """First character of `town`, uppercased — `"Ang Mo Kio"` -> `"A"`."""
    text = "" if town is None else str(town).strip()
    if not text:
        logger.warning("Blank town for identifier construction; using 'X'")
        return "X"
    return text[0].upper()


def _avg_price_to_digits(avg_price: float) -> str:
    """First 2 digits of the integer part of an average price, zero-padded to width 2.

    An average of 230000 gives `"23"` — that's the brief's own worked example. Padding a
    sub-$1,000 average is an edge case that doesn't actually happen in this dataset's price range,
    but it's handled the same way as `extract_block_digits` for consistency.
    """
    if pd.isna(avg_price):
        return "00"
    return str(int(avg_price))[:2].zfill(2)


def compute_group_avg_price_digits(
    df: pd.DataFrame,
    month_col: str = "month",
    town_col: str = "town",
    flat_type_col: str = "flat_type",
    price_col: str = "resale_price",
) -> pd.Series:
    """The 2-digit average-price-group code for every row — the average `resale_price` grouped
    by `(month, town, flat_type)`, matching the brief's worked example (Ang Mo Kio, 2 ROOM,
    Jan 2017, average $230,000 -> `"23"`).
    """
    group_avg = df.groupby([month_col, town_col, flat_type_col])[price_col].transform("mean")
    return group_avg.map(_avg_price_to_digits)


def build_resale_identifier_code(
    block: object, avg_price_digits: str, month: object, town: object
) -> str:
    """Put together the 9-character Resale Identifier: `S` + block(3) + avg-price(2) + month(2)
    + town-initial(1).
    """
    return (
        "S"
        + extract_block_digits(block)
        + avg_price_digits
        + compute_month_digits(month)
        + compute_town_initial(town)
    )


def assign_resale_identifier(
    df: pd.DataFrame,
    block_col: str = "block",
    month_col: str = "month",
    town_col: str = "town",
    flat_type_col: str = "flat_type",
    price_col: str = "resale_price",
) -> pd.DataFrame:
    """Return a copy of `df` with `resale_identifier` (plain code) and `resale_identifier_hash`
    (its SHA-256 digest) added. `df` should be the Cleaned dataset — the average-price grouping
    gets computed over exactly these rows, so it matters what's passed in here.
    """
    result = df.copy()
    avg_price_digits = compute_group_avg_price_digits(
        result, month_col, town_col, flat_type_col, price_col
    )
    result[RESALE_IDENTIFIER_COL] = [
        build_resale_identifier_code(block, digits, month, town)
        for block, digits, month, town in zip(
            result[block_col], avg_price_digits, result[month_col], result[town_col]
        )
    ]
    result[RESALE_IDENTIFIER_HASH_COL] = result[RESALE_IDENTIFIER_COL].map(
        lambda code: hashlib.sha256(code.encode("utf-8")).hexdigest()
    )
    logger.info("Assigned resale_identifier and resale_identifier_hash to %d rows", len(result))
    return result


def flag_identifier_collisions(
    df: pd.DataFrame, identifier_col: str = RESALE_IDENTIFIER_HASH_COL
) -> pd.DataFrame:
    """Return a copy of `df` with `resale_identifier_collision` marking every row whose
    `identifier_col` value shows up more than once.

    Doesn't deduplicate or drop anything — collisions are expected here, given how coarse the
    identifier is by design, and just get reported through the run manifest.
    """
    result = df.copy()
    counts = result[identifier_col].map(result[identifier_col].value_counts())
    result[IDENTIFIER_COLLISION_COL] = counts > 1

    n_collisions = int(result[IDENTIFIER_COLLISION_COL].sum())
    if n_collisions:
        logger.warning(
            "%d row(s) share a %s with at least one other row (expected given the identifier's "
            "coarse construction, not an error)", n_collisions, identifier_col,
        )
    return result
