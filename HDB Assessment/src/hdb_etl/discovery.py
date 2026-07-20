"""Finds the source CSV files, without ever naming one of them.

The pipeline needs to keep working if a file gets added, renamed, or reorganised — a future year's
extract landing in the same directory, say — so no filename shows up literally anywhere here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


def find_source_files(raw_data_dir: Path) -> List[Path]:
    """Return every `*.csv` file directly under `raw_data_dir`, sorted.

    The sort isn't just for tidy output — `schema.py` numbers rows in whatever order it gets the
    files, so without a stable order the row lineage wouldn't be reproducible run to run.
    """
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Source data directory not found: {raw_data_dir}")

    files = sorted(raw_data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files discovered under: {raw_data_dir}")

    logger.info("Discovered %d source CSV file(s) under %s", len(files), raw_data_dir)
    for f in files:
        logger.debug("Discovered source file: %s", f.name)
    return files
