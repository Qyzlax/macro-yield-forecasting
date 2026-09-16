"""Validation helpers for Silver-layer datasets."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import pandas as pd

EXPECTED_COLUMNS = {"date", "maturity_years", "zero_yield"}
TIME_SERIES_COLUMNS = {"date", "series_id", "value"}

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


def validate_time_series(
    df: pd.DataFrame,
    *,
    expected_series: str | Collection[str],
    frequency: str | Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> None:
    """Validate invariants shared by ordinary long-form time series.

    ``frequency`` may be ``"daily"``, ``"monthly"``, or a mapping from
    series ID to either value for mixed-frequency datasets. Daily validation
    does not require calendar continuity because market series omit weekends
    and holidays.
    """

    if df.empty:
        raise ValueError("Time-series dataset contains no observations")

    missing_columns = TIME_SERIES_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Time-series dataset is missing columns: {sorted(missing_columns)}"
        )

    expected = (
        {expected_series}
        if isinstance(expected_series, str)
        else set(expected_series)
    )
    if not expected:
        raise ValueError("expected_series must not be empty")
    actual = set(df["series_id"].dropna().unique())
    if actual != expected or df["series_id"].isna().any():
        raise ValueError(
            f"Expected series IDs {sorted(expected)}, found {sorted(actual)}"
        )

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError("Time-series dates must use a datetime dtype")
    if df["date"].isna().any():
        raise ValueError("Time-series dataset contains invalid or null dates")
    if not pd.api.types.is_numeric_dtype(df["value"]):
        raise ValueError("Time-series values must be numeric")
    if not allow_missing and df["value"].isna().any():
        raise ValueError("Time-series dataset contains missing values")
    if df.duplicated(["series_id", "date"]).any():
        raise ValueError("Time-series dataset contains duplicate observations")

    if isinstance(frequency, Mapping):
        unknown_frequency_ids = set(frequency).difference(expected)
        missing_frequency_ids = expected.difference(frequency)
        if unknown_frequency_ids or missing_frequency_ids:
            raise ValueError("Frequency mapping must cover the expected series")
        frequencies = frequency
    else:
        frequencies = dict.fromkeys(expected, frequency)

    for series_id, series in df.groupby("series_id", sort=False):
        dates = series["date"]
        if not dates.is_monotonic_increasing:
            raise ValueError(f"Dates are not increasing for {series_id}")

        series_frequency = frequencies[series_id]
        if series_frequency not in {None, "daily", "monthly"}:
            raise ValueError(f"Unsupported frequency {series_frequency!r}")
        if series_frequency == "monthly" and not dates.dt.is_month_start.all():
            raise ValueError(
                f"Monthly dates must be period starts for {series_id}"
            )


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
