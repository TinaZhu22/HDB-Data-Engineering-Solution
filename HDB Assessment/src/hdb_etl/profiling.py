"""Works out the categorical domains and statistical boundaries used for validation.

No hand-typed list of category values or thresholds lives here — everything's computed fresh from
the data each run, so a new town, flat type, or shift in the price distribution just gets picked up
automatically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

#: Which columns count as categorical here — this is just schema knowledge (which columns hold
#: categories), not the actual list of values, which gets derived separately below.
CATEGORICAL_COLUMNS = ("town", "flat_type", "flat_model", "storey_range")

#: Columns we derive outlier boundaries for.
NUMERIC_BOUNDARY_COLUMNS = ("resale_price", "floor_area_sqm")


@dataclass(frozen=True)
class StatisticalBoundary:
    """IQR-derived plausibility bounds for one numeric column."""

    q1: float
    q3: float
    iqr: float
    lower_bound: float
    upper_bound: float


@dataclass(frozen=True)
class Profile:
    """Reference domains and boundaries used by validation and anomaly detection."""

    categorical_domains: Dict[str, FrozenSet[str]]
    statistical_boundaries: Dict[str, StatisticalBoundary]

    def as_manifest_dict(self) -> Dict[str, object]:
        """A JSON-serializable version of this, for the run manifest."""
        return {
            "categorical_domains": {
                col: sorted(values) for col, values in self.categorical_domains.items()
            },
            "statistical_boundaries": {
                col: {
                    "q1": b.q1,
                    "q3": b.q3,
                    "iqr": b.iqr,
                    "lower_bound": b.lower_bound,
                    "upper_bound": b.upper_bound,
                }
                for col, b in self.statistical_boundaries.items()
            },
        }


def derive_categorical_domains(
    reference_df: pd.DataFrame,
    columns: Iterable[str] = CATEGORICAL_COLUMNS,
) -> Dict[str, FrozenSet[str]]:
    """Work out the valid-value domain for each categorical column in `reference_df`.

    Assumes `reference_df` has already been through `normalize.py`, so spelling variants of the
    same category have already collapsed into a single value by the time this sees them.
    """
    domains: Dict[str, FrozenSet[str]] = {}
    for col in columns:
        if col not in reference_df.columns:
            continue
        values = reference_df[col].dropna()
        domain = frozenset(values.unique())
        domains[col] = domain
        logger.info("Derived domain for %s: %d distinct values", col, len(domain))
    return domains


def derive_statistical_boundaries(
    target_df: pd.DataFrame,
    columns: Iterable[str] = NUMERIC_BOUNDARY_COLUMNS,
    iqr_multiplier: float = 1.5,
) -> Dict[str, StatisticalBoundary]:
    """Work out IQR-based outlier boundaries for each numeric column in `target_df`.

    Uses the target-period rows specifically, not the full multi-decade history — the bounds are
    meant to describe the population actually being validated, not everything on record.
    """
    boundaries: Dict[str, StatisticalBoundary] = {}
    for col in columns:
        if col not in target_df.columns:
            continue
        numeric = pd.to_numeric(target_df[col], errors="coerce").dropna()
        if numeric.empty:
            continue
        q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        boundaries[col] = StatisticalBoundary(
            q1=float(q1), q3=float(q3), iqr=float(iqr),
            lower_bound=float(lower), upper_bound=float(upper),
        )
        logger.info(
            "Derived boundary for %s: [%.2f, %.2f] (q1=%.2f q3=%.2f iqr=%.2f)",
            col, lower, upper, q1, q3, iqr,
        )
    return boundaries


def build_profile(
    full_master_df_normalized: pd.DataFrame,
    target_period_df_normalized: pd.DataFrame,
    iqr_multiplier: float = 1.5,
) -> Profile:
    """Build the `Profile` that `validate.py` and `anomalies.py` check records against.

    Categorical domains come from the full, all-years master dataset (the broadest reference we
    have); statistical boundaries come from just the target-period subset.
    """
    domains = derive_categorical_domains(full_master_df_normalized)
    boundaries = derive_statistical_boundaries(target_period_df_normalized, iqr_multiplier=iqr_multiplier)
    return Profile(categorical_domains=domains, statistical_boundaries=boundaries)
