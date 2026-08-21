"""
Gathers zero curve data from BoC
Author: Nicholas Vergara
Last Updated: August 20, 2026
"""

import json
from os import PathLike
from pathlib import Path
from typing import Any

import pandas as pd
import requests

DEFAULT_TIMEOUT_SECONDS = 30


def download_zero_curve(
    url: str,
    output_path: str | PathLike[str],
) -> Path:
    """Download the Bank of Canada zero curve to the Bronze layer."""

    params = {
        "lookupPage": "lookup_yield_curve.php",
        "startRange": "1986-01-01",
        "searchRange": "all",
        "submit": "Submit",
    }

    response = requests.get(
        url,
        params=params,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    if not response.content:
        raise ValueError("Downloaded an empty zero-curve response")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_bytes(response.content)

    return destination


def read_zero_curve(path: str | PathLike[str]) -> pd.DataFrame:
    """Read a raw zero-curve CSV into a wide DataFrame."""

    df = pd.read_csv(
        path,
        na_values=["na"],
        parse_dates=["Date"],
        skipinitialspace=True,
    )

    return df


def transform_zero_curve(wide: pd.DataFrame) -> pd.DataFrame:
    """Transform a wide zero-curve DataFrame into long form."""

    maturity_columns = wide.columns[
        wide.columns.str.fullmatch(r"ZC\d+YR")
    ].tolist()

    long = wide.rename(columns={"Date": "date"}).melt(
        id_vars="date",
        value_vars=maturity_columns,
        var_name="maturity",
        value_name="zero_yield",
    )

    long["maturity_years"] = (
        long["maturity"]
        .str.extract(r"^ZC(\d+)YR$", expand=False)
        .astype(float)
        / 100
    )

    long = (
        long.drop(columns="maturity")
        .sort_values(["date", "maturity_years"])
        .reset_index(drop=True)
    )

    return long


def save_zero_curve(
    df: pd.DataFrame,
    output_path: str | PathLike[str],
) -> Path:
    """Save the transformed zero curve to a Silver-layer Parquet file."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(destination, index=False)

    return destination


def save_metadata(
    metadata: dict[str, Any],
    output_path: str | PathLike[str],
) -> Path:
    """Save ingestion metadata as a human-readable JSON sidecar."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    return destination
