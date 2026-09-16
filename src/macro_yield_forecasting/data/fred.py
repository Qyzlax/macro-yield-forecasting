"""
Gathers data from Federal Reserve Economic Data (FRED)
Author: Nicholas Vergara
Last Updated: September 15, 2026
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from macro_yield_forecasting.data.validation import validate_time_series

FRED_OBSERVATIONS_URL = (
    "https://api.stlouisfed.org/fred/series/observations"
)
DEFAULT_TIMEOUT_SECONDS = 30

# FRED reports Treasury yields in percentage points. Recession observations are
# already binary and therefore must not be scaled.
FRED_SERIES = {
    "USREC": {"series_id": "US_RECESSION", "scale": 1.0},
    "DGS3MO": {"series_id": "US_TSY_3M", "scale": 0.01},
    "DGS2": {"series_id": "US_TSY_2Y", "scale": 0.01},
    "DGS10": {"series_id": "US_TSY_10Y", "scale": 0.01},
}

SILVER_COLUMNS = ["date", "series_id", "value", "source"]


def download_fred_series(
    series_id: str,
    output_path: str | PathLike[str] | None = None,
    *,
    api_key: str | None = None,
    observation_start: str | None = None,
    observation_end: str | None = None,
    realtime_start: str | None = None,
    realtime_end: str | None = None,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Download one FRED series as an unmodified Bronze-layer JSON file.

    ``api_key`` defaults to the ``FRED_API_KEY`` environment variable. The
    observation and real-time bounds use FRED's ISO ``YYYY-MM-DD`` format and
    are omitted from the request when not supplied.
    """

    if not series_id or not series_id.strip():
        raise ValueError("series_id must not be empty")

    load_dotenv()
    resolved_api_key = api_key or os.getenv("FRED_API_KEY")
    if not resolved_api_key or not resolved_api_key.strip():
        raise ValueError(
            "A FRED API key is required; pass api_key or set FRED_API_KEY"
        )

    params = {
        "series_id": series_id,
        "api_key": resolved_api_key,
        "file_type": "json",
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": realtime_start,
        "realtime_end": realtime_end,
    }
    # Omitting unspecified bounds lets FRED apply its documented defaults.
    request_params = {
        key: value for key, value in params.items() if value is not None
    }

    client = session or requests
    response = client.get(
        FRED_OBSERVATIONS_URL,
        params=request_params,
        timeout=timeout,
    )
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"FRED returned an empty response for {series_id}")

    # Validate before persisting so HTML error pages are not stored as JSON.
    try:
        payload = response.json()
    except (requests.exceptions.JSONDecodeError, ValueError) as error:
        raise ValueError(
            f"FRED returned invalid JSON for {series_id}"
        ) from error
    if not isinstance(payload, Mapping):
        raise TypeError("FRED response must be a JSON object")
    if not isinstance(payload.get("observations"), list):
        raise TypeError("FRED response does not contain an observations list")

    destination = (
        Path(output_path)
        if output_path is not None
        else Path("data/bronze/fred", f"{series_id}.json")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)
    return destination


def transform_fred_series(
    raw: str | PathLike[str] | Mapping[str, Any],
    internal_series_id: str,
    *,
    scale: float = 1.0,
) -> pd.DataFrame:
    """Transform a FRED response into the common Silver representation.

    FRED uses ``'.'`` for missing observations; these become ``NaN``. Set
    ``scale=0.01`` for percentage-rate series and leave the default for binary
    or index series such as ``USREC``.
    """

    if not internal_series_id or not internal_series_id.strip():
        raise ValueError("internal_series_id must not be empty")

    if isinstance(raw, Mapping):
        payload = raw
    else:
        with Path(raw).open(encoding="utf-8") as source:
            payload = json.load(source)

    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise TypeError("FRED response does not contain an observations list")

    transformed = pd.DataFrame(
        (
            {
                "date": observation.get("date"),
                "series_id": internal_series_id,
                "value": observation.get("value"),
                "source": "FRED",
            }
            for observation in observations
            if isinstance(observation, Mapping)
        ),
        columns=SILVER_COLUMNS,
    )
    transformed["date"] = pd.to_datetime(
        transformed["date"], errors="coerce"
    )
    transformed["value"] = (
        pd.to_numeric(transformed["value"], errors="coerce") * scale
    )
    return transformed.sort_values("date").reset_index(drop=True)


def transform_configured_fred_series(
    raw: str | PathLike[str] | Mapping[str, Any],
    fred_series_id: str,
) -> pd.DataFrame:
    """Transform one of the Stage 1 FRED series using its configured mapping."""

    try:
        config = FRED_SERIES[fred_series_id]
    except KeyError as error:
        supported = ", ".join(FRED_SERIES)
        raise ValueError(
            f"Unsupported FRED series {fred_series_id!r}; expected {supported}"
        ) from error
    return transform_fred_series(
        raw,
        str(config["series_id"]),
        scale=float(config["scale"]),
    )


def validate_fred_observations(df: pd.DataFrame) -> None:
    """Validate the combined Stage 1 FRED Silver dataset."""

    expected_ids = {
        str(config["series_id"]) for config in FRED_SERIES.values()
    }
    validate_time_series(
        df,
        expected_series=expected_ids,
        frequency={
            "US_RECESSION": "monthly",
            "US_TSY_3M": "daily",
            "US_TSY_2Y": "daily",
            "US_TSY_10Y": "daily",
        },
        allow_missing=True,
    )
    if set(df.columns) != set(SILVER_COLUMNS):
        raise ValueError("FRED observations have unexpected Silver columns")
    if df["source"].isna().any() or not df["source"].eq("FRED").all():
        raise ValueError("FRED observations contain an unexpected source")

    recession = df.loc[df["series_id"].eq("US_RECESSION"), "value"]
    if recession.isna().any() or not recession.isin({0, 1}).all():
        raise ValueError("Recession observations must be binary 0/1 values")

    treasury = df.loc[df["series_id"].str.startswith("US_TSY_"), "value"]
    observed_treasury = treasury.dropna()
    if not observed_treasury.between(-0.05, 0.30, inclusive="neither").all():
        raise ValueError("Treasury yields must lie between -0.05 and 0.30")


def save_fred_series(
    df: pd.DataFrame,
    output_path: str | PathLike[str],
) -> Path:
    """Save a transformed FRED series to a Silver-layer Parquet file."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destination, index=False)
    return destination
