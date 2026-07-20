"""Pipeline configuration: paths and tunable parameters.

Everything's a `pathlib.Path`, resolved relative to a project root you pass in, so nothing here
ever depends on a specific machine's absolute paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

#: HDB flats are issued on a 99-year lease. Not stated anywhere in the source CSVs — used to
#: compute `remaining_lease` for every accepted record, as of whatever day the pipeline runs.
DEFAULT_LEASE_TERM_YEARS: int = 99

#: Multiplier applied to the IQR when working out statistical outlier boundaries.
DEFAULT_IQR_MULTIPLIER: float = 1.5

#: The required transaction window, as `YYYY-MM` strings so they compare directly against `month`.
DEFAULT_PERIOD_START: str = "2012-01"
DEFAULT_PERIOD_END: str = "2016-12"


@dataclass(frozen=True)
class Config:
    """Resolved paths and parameters for one pipeline run."""

    project_root: Path
    raw_data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    cleaned_dir: Path = field(init=False)
    transformed_dir: Path = field(init=False)
    hashed_dir: Path = field(init=False)
    failed_dir: Path = field(init=False)
    manifest_dir: Path = field(init=False)

    period_start: str = DEFAULT_PERIOD_START
    period_end: str = DEFAULT_PERIOD_END
    lease_term_years: int = DEFAULT_LEASE_TERM_YEARS
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER
    output_basename: str = "hdb_resale_2012_01_to_2016_12"
    #: The date remaining lease gets computed against. `None` just means "use today's date at run
    #: time" — it's a field rather than a hardcoded `date.today()` call so tests can pin it to
    #: something fixed instead of getting a different answer depending on when they happen to run.
    as_of_date: Optional[date] = None

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        object.__setattr__(self, "project_root", root)
        object.__setattr__(self, "raw_data_dir", root / "ResaleFlatPrices")
        object.__setattr__(self, "raw_dir", root / "data" / "raw")
        object.__setattr__(self, "cleaned_dir", root / "data" / "cleaned")
        object.__setattr__(self, "transformed_dir", root / "data" / "transformed")
        object.__setattr__(self, "hashed_dir", root / "data" / "hashed")
        object.__setattr__(self, "failed_dir", root / "data" / "failed")
        object.__setattr__(self, "manifest_dir", root / "data" / "manifest")

    @classmethod
    def from_repo_root(cls, **overrides: object) -> "Config":
        """Build a `Config` rooted wherever `src/hdb_etl` actually lives.

        Works out the root from this file's own location, so you can run the pipeline from any
        working directory and it'll still find the right paths.
        """
        repo_root = Path(__file__).resolve().parents[2]
        return cls(project_root=repo_root, **overrides)  # type: ignore[arg-type]
