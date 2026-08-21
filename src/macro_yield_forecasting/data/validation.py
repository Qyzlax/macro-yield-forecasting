"""
Validates silver zero curve data
Author: Nicholas Vergara
Last Updated: August 20, 2026
"""

from dataclasses import dataclass

import pandas as pd

EXPECTED_COLUMNS = {"date", "maturity_years", "zero_yield"}

MIN_MATURITY_YEARS = 0.25
MAX_MATURITY_YEARS = 30.0
MATURITY_STEP_YEARS = 0.25
EXPECTED_MATURITY_COUNT = 120

MIN_ZERO_YIELD = -0.10
MAX_ZERO_YIELD = 0.50


@dataclass(frozen=True)
class ZeroCurveValidation:
    """Summary statistics for a successfully validated zero curve."""

    minimum_maturity_years: float
    maximum_maturity_years: float
    missing_yield_percentage: float


def validate_zero_curve(df: pd.DataFrame) -> ZeroCurveValidation:
    """Validate hard invariants for a transformed zero-curve dataset."""

    if df.empty:
        raise ValueError("Zero-curve dataset contains no observations")

    if set(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns: expected {EXPECTED_COLUMNS}, "
            f"got {set(df.columns)}"
        )

    if df["date"].isna().any():
        raise ValueError("Zero-curve dataset contains null dates")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError("Zero-curve 'date' column must be datetime")

    maturities = df["maturity_years"]

    if maturities.isna().any():
        raise ValueError("Zero-curve dataset contains null maturities")

    if not maturities.between(
        MIN_MATURITY_YEARS,
        MAX_MATURITY_YEARS,
        inclusive="both",
    ).all():
        raise ValueError("Maturity outside expected range 0.25–30.00 years")

    maturity_grid_position = maturities / MATURITY_STEP_YEARS

    if not maturity_grid_position.mod(1).eq(0).all():
        raise ValueError(
            "Maturities must lie on the quarter-year grid "
            "{0.25, 0.50, ..., 30.00}"
        )

    maturity_count = maturities.nunique()

    if maturity_count != EXPECTED_MATURITY_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MATURITY_COUNT} unique maturities, "
            f"found {maturity_count}"
        )

    if df.duplicated(subset=["date", "maturity_years"]).any():
        raise ValueError(
            "Duplicate (date, maturity_years) observations found"
        )

    non_missing_yields = df["zero_yield"].dropna()

    invalid_yields = ~non_missing_yields.between(
        MIN_ZERO_YIELD,
        MAX_ZERO_YIELD,
        inclusive="neither",
    )

    if invalid_yields.any():
        raise ValueError(
            "Zero yields found outside sanity bounds "
            f"({MIN_ZERO_YIELD}, {MAX_ZERO_YIELD})"
        )

    return ZeroCurveValidation(
        minimum_maturity_years=float(maturities.min()),
        maximum_maturity_years=float(maturities.max()),
        missing_yield_percentage=float(df["zero_yield"].isna().mean() * 100),
    )
