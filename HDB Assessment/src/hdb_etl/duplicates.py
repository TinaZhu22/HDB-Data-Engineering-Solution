"""Resolves duplicate business keys — every original column except `resale_price`.

When a group of rows shares a key, the higher-priced row gets kept and the rest go to Failed. Each
discarded row keeps a `DUPLICATE:*` reason code and a pointer back at whichever row survived, so
nothing just vanishes.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from hdb_etl.validate import FAILURE_STAGES_COL, IS_REJECTED_COL, REJECT_REASONS_COL

logger = logging.getLogger(__name__)

#: The columns that make up a transaction's "natural key" — everything but `resale_price`.
BUSINESS_KEY_CANDIDATE_COLUMNS = (
    "month",
    "town",
    "flat_type",
    "block",
    "street_name",
    "storey_range",
    "floor_area_sqm",
    "flat_model",
    "lease_commence_date",
    "remaining_lease",
)

STAGE_DUPLICATE = "DUPLICATE"
REASON_LOWER_PRICE_DISCARDED = "DUPLICATE_LOWER_PRICE_DISCARDED"
REASON_EXACT_MATCH_DISCARDED = "DUPLICATE_EXACT_MATCH_DISCARDED"

DUPLICATE_GROUP_ID_COL = "duplicate_group_id"
DUPLICATE_FLAG_COL = "duplicate_flag"
DUPLICATE_EXACT_FLAG_COL = "duplicate_exact_flag"
DUPLICATE_GROUP_SIZE_COL = "duplicate_group_size"
DUPLICATE_KEPT_RECORD_ID_COL = "duplicate_kept_record_id"

_NA_SENTINEL = "\x00__NA__\x00"


def get_business_key_columns(df: pd.DataFrame) -> List[str]:
    """Work out which columns to use for the business key, preferring `{col}_raw` (the original
    source value, before normalization) over the cleaned-up column when both exist.
    """
    columns: List[str] = []
    for col in BUSINESS_KEY_CANDIDATE_COLUMNS:
        raw_col = f"{col}_raw"
        if raw_col in df.columns:
            columns.append(raw_col)
        elif col in df.columns:
            columns.append(col)
    return columns


def _composite_key(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    key_frame = df[columns].astype(str).fillna(_NA_SENTINEL)
    return key_frame.agg("|".join, axis=1)


def resolve_duplicates(
    df: pd.DataFrame,
    key_columns: Optional[List[str]] = None,
    price_col: str = "resale_price",
    record_id_col: str = "record_id",
    source_row_number_col: str = "source_row_number",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into `(kept_df, discarded_df)` by resolving business-key duplicate groups.

    Within a group sharing a business key, the row with the highest `price_col` wins and the rest
    get discarded. If two rows tie exactly on price — a true full duplicate — the one with the
    lower `source_row_number_col` wins, since the brief only says what to do for *unequal* prices.

    `kept_df` picks up `duplicate_flag`, `duplicate_group_id` (only set for actual duplicate
    groups), `duplicate_group_size`, and `duplicate_exact_flag` (true if there was a price tie at
    the top). `discarded_df` picks up `validation_failure_stages`/`validation_reject_reasons`
    (reusing `validate.py`'s columns so Failed ends up with one consistent schema either way),
    `is_rejected=True`, and `duplicate_kept_record_id` pointing at whichever row survived.
    """
    result = df.copy()
    if key_columns is None:
        key_columns = get_business_key_columns(result)

    composite = _composite_key(result, key_columns)
    group_sizes = composite.map(composite.value_counts())
    is_duplicate_group = group_sizes > 1

    codes, _ = pd.factorize(composite, sort=True)
    group_id = pd.Series(codes, index=result.index).astype("Int64")

    sort_frame = pd.DataFrame(
        {
            "_composite_key": composite,
            "_price": result[price_col],
            "_source_row_number": pd.to_numeric(result[source_row_number_col], errors="coerce"),
        },
        index=result.index,
    ).sort_values(
        by=["_composite_key", "_price", "_source_row_number"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    winner_index = sort_frame.groupby("_composite_key", sort=False).head(1).index

    kept_mask = result.index.isin(winner_index)
    kept_df = result.loc[kept_mask].copy()
    discarded_df = result.loc[~kept_mask].copy()

    kept_df[DUPLICATE_GROUP_ID_COL] = group_id.where(is_duplicate_group, other=pd.NA).loc[
        kept_df.index
    ]
    kept_df[DUPLICATE_FLAG_COL] = is_duplicate_group.loc[kept_df.index]
    kept_df[DUPLICATE_GROUP_SIZE_COL] = group_sizes.loc[kept_df.index].astype(int)

    tie_count_at_max = result.groupby(composite)[price_col].transform(
        lambda s: int((s == s.max()).sum())
    )
    kept_df[DUPLICATE_EXACT_FLAG_COL] = (tie_count_at_max.loc[kept_df.index] > 1) & is_duplicate_group.loc[
        kept_df.index
    ]

    if len(discarded_df):
        winner_lookup = pd.DataFrame(
            {
                "_composite_key": composite.loc[kept_df.index].values,
                "_winner_price": kept_df[price_col].values,
                DUPLICATE_KEPT_RECORD_ID_COL: kept_df[record_id_col].values,
            }
        ).set_index("_composite_key")

        discarded_composite = composite.loc[discarded_df.index]
        discarded_df[DUPLICATE_KEPT_RECORD_ID_COL] = discarded_composite.map(
            winner_lookup[DUPLICATE_KEPT_RECORD_ID_COL]
        )
        winner_price_for_discard = discarded_composite.map(winner_lookup["_winner_price"])

        reasons = np.where(
            discarded_df[price_col].to_numpy() == winner_price_for_discard.to_numpy(),
            REASON_EXACT_MATCH_DISCARDED,
            REASON_LOWER_PRICE_DISCARDED,
        )
        discarded_df[FAILURE_STAGES_COL] = STAGE_DUPLICATE
        discarded_df[REJECT_REASONS_COL] = [f"{STAGE_DUPLICATE}:{r}" for r in reasons]
        discarded_df[IS_REJECTED_COL] = True
        discarded_df[DUPLICATE_GROUP_ID_COL] = group_id.loc[discarded_df.index]

    logger.info(
        "Duplicate resolution: %d/%d rows kept, %d discarded (%d duplicate group(s))",
        len(kept_df), len(result), len(discarded_df),
        int(is_duplicate_group.loc[kept_df.index].sum()),
    )
    return kept_df, discarded_df
