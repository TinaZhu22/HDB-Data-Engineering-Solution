"""Copying source files raw, and reading them without pandas guessing at the data.

Two things happen here:
  1. Every discovered file gets a checksummed, byte-for-byte copy taken before any parsing, so a
     run stays reproducible even if `ResaleFlatPrices/` changes later (the 2017-onwards file is
     still growing).
  2. CSVs get read in as plain strings with no NA inference, so nothing — leading zeros, block
     suffixes, odd formatting — gets silently rewritten on the way in.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)

_CHECKSUM_CHUNK_SIZE = 1024 * 1024


def compute_checksum(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHECKSUM_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_raw_file(source: Path, dest_dir: Path) -> Dict[str, object]:
    """Copy `source` byte-for-byte into `dest_dir`, checking the copy actually matches.

    Returns a small lineage record (source path, destination path, size, checksum). Raises
    `IOError` if the copy doesn't verify against the original.
    """
    source = Path(source)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / source.name

    source_checksum = compute_checksum(source)
    shutil.copy2(source, dest)
    dest_checksum = compute_checksum(dest)

    if dest_checksum != source_checksum:
        raise IOError(f"Checksum mismatch copying {source} -> {dest}: raw copy is not byte-identical")

    logger.info("Copied raw file %s -> %s (sha256=%s)", source.name, dest, source_checksum)
    return {
        "source_file": source.name,
        "source_path": str(source),
        "raw_copy_path": str(dest),
        "size_bytes": source.stat().st_size,
        "sha256": source_checksum,
    }


def read_source_csv(path: Path) -> pd.DataFrame:
    """Read one source CSV with every column coming in as a plain string.

    `keep_default_na=False` plus an empty `na_values` list stops pandas from guessing a cell means
    NaN based on its text (a town literally named "NA", for instance) — a blank cell just becomes
    an empty string. That leaves NaN meaning one specific thing once schema union happens: a column
    this particular file didn't have at all (see `schema.py`).
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    logger.info("Read %s: %d rows, %d columns", Path(path).name, len(df), df.shape[1])
    return df
