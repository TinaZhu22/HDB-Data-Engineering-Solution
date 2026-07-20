"""Synthetic tests proving domains/boundaries are derived from data, never hardcoded."""

import pandas as pd

from hdb_etl.profiling import build_profile, derive_categorical_domains, derive_statistical_boundaries


def test_domain_picks_up_a_never_before_seen_synthetic_category() -> None:
    df = pd.DataFrame({"town": ["ANG MO KIO", "MADE UP TOWN", "MADE UP TOWN"]})

    domains = derive_categorical_domains(df, columns=["town"])

    assert domains["town"] == frozenset({"ANG MO KIO", "MADE UP TOWN"})


def test_statistical_boundaries_computed_from_target_period_only() -> None:
    # a narrow, tightly-clustered synthetic distribution should yield tight bounds
    df = pd.DataFrame({"resale_price": [100, 100, 100, 100, 100, 100, 100, 500000]})

    boundaries = derive_statistical_boundaries(df, columns=["resale_price"], iqr_multiplier=1.5)

    assert boundaries["resale_price"].q1 == 100
    assert 500000 > boundaries["resale_price"].upper_bound


def test_build_profile_uses_full_dataset_for_domains_and_target_for_boundaries() -> None:
    full = pd.DataFrame({"town": ["ANG MO KIO", "RARE TOWN"], "resale_price": [300000, 9999999]})
    target = pd.DataFrame({"town": ["ANG MO KIO"], "resale_price": [300000]})

    profile = build_profile(full, target, iqr_multiplier=1.5)

    # RARE TOWN only exists outside the target period but is still in the domain (full-dataset scope)
    assert "RARE TOWN" in profile.categorical_domains["town"]
    # the 9999999 outlier is outside the target period, so it must not distort target-period bounds
    assert profile.statistical_boundaries["resale_price"].upper_bound < 9999999
