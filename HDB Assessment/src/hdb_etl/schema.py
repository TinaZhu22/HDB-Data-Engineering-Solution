"""Merges the source files by column name and tags every row with where it came from.

If a file's missing a column — `remaining_lease` is the example here — its rows just get NaN
there, which is a different thing from a row that has the column but the cell's blank (see
`extract.read_source_csv` for how that distinction survives ingest).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List

import pandas as pd

logger = logging.getLogger(__name__)

SOURCE_FILE_COL = "source_file"
SOURCE_ROW_NUMBER_COL = "source_row_number"


def union_columns(frames: List[pd.DataFrame]) -> List[str]:
    """Work out the ordered union of column names across `frames`.

    Columns are ordered by when they're first seen across the files, not alphabetically and not
    from a fixed list — so a newly discovered source file just extends the union on its own.
    """
    ordered: List[str] = []
    seen = set()
    for df in frames:
        for col in df.columns:
            if col not in seen:
                seen.add(col)
                ordered.append(col)
    return ordered


def build_master_dataset(
    source_files: List[Path],
    reader: Callable[[Path], pd.DataFrame],
) -> pd.DataFrame:
    """Read every source file and merge them by column name into one DataFrame.

    Every row gets `source_file` and `source_row_number` (1-indexed, header not counted) before
    anything's concatenated, so it can be traced back to exactly where it came from — needed for
    reject reporting no matter which later stage ends up rejecting it.
    """
    frames: List[pd.DataFrame] = []
    for path in source_files:
        df = reader(path)
        df = df.copy()
        df[SOURCE_FILE_COL] = path.name
        df[SOURCE_ROW_NUMBER_COL] = range(1, len(df) + 1)
        frames.append(df)

    ordered_columns = union_columns(frames)
    full_column_order = ordered_columns + [SOURCE_FILE_COL, SOURCE_ROW_NUMBER_COL]
    # de-duplicate in case source_file/source_row_number ever collided with a source column name
    full_column_order = list(dict.fromkeys(full_column_order))

    master = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    master = master.reindex(columns=full_column_order)

    logger.info(
        "Built master dataset: %d rows, %d columns (union of %d source files)",
        len(master),
        master.shape[1],
        len(source_files),
    )
    return master
