"""Download and transform Statistics Canada tables.

The generic ingestion functions in this module deliberately stop at reading a
raw table. Dataset-specific selection is performed by the ``transform_*``
functions so that the Bronze ZIP remains an unmodified source artifact.

Author: Nicholas Vergara
Last Updated: August 28, 2026
"""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

# StatCan full-table files can be hundreds of megabytes. Requests may therefore
# spend substantially longer between response chunks than ordinary JSON APIs.
DEFAULT_TIMEOUT_SECONDS = 300
WDS_DISCOVERY_ATTEMPTS = 3
WDS_BASE_URL = "https://www150.statcan.gc.ca/t1/wds/rest"

STATCAN_TABLES = {
    "cpi": "18100004",
    "labour": "14100287",
    "gdp": "36100434",
    "gdp_realtime": "36100491",
}

LABOUR_SERIES = {
    "Unemployment rate": "CAN_UNEMP_RATE",
    "Employment": "CAN_EMPLOYMENT",
    "Labour force": "CAN_LABOUR_FORCE",
    "Participation rate": "CAN_PARTICIPATION_RATE",
}

STANDARD_COLUMNS = ["date", "series_id", "value"]
REALTIME_COLUMNS = ["observation_date", "vintage_date", "series_id", "value"]


def _normalise_pid(pid: str | int) -> str:
    """Return the eight-digit WDS product ID for a displayed table number."""

    digits = "".join(character for character in str(pid) if character.isdigit())
    if len(digits) == 10 and digits.endswith("01"):
        digits = digits[:-2]
    if len(digits) != 8:
        raise ValueError(
            "A StatCan PID must contain eight digits (or a table number "
            "ending in -01)"
        )
    return digits


def get_table_download_url(
    pid: str | int,
    *,
    language: str = "en",
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Ask the StatCan WDS for the current full-table CSV ZIP URL."""

    if language not in {"en", "fr"}:
        raise ValueError("language must be 'en' or 'fr'")

    product_id = _normalise_pid(pid)
    client = session or requests
    discovery_url = (
        f"{WDS_BASE_URL}/getFullTableDownloadCSV/{product_id}/{language}"
    )
    for attempt in range(1, WDS_DISCOVERY_ATTEMPTS + 1):
        try:
            response = client.get(discovery_url, timeout=timeout)
            break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == WDS_DISCOVERY_ATTEMPTS:
                raise
    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, Mapping):
        raise TypeError("StatCan WDS returned an unexpected response")
    status = payload.get("status")
    if status not in {None, "SUCCESS"}:
        raise RuntimeError(f"StatCan WDS request failed with status {status!r}")

    download_url = payload.get("object")
    if isinstance(download_url, Mapping):
        download_url = download_url.get("downloadUrl")
    if not isinstance(download_url, str) or not download_url.strip():
        raise ValueError("StatCan WDS response contains no download URL")

    parsed = urlparse(download_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("StatCan WDS returned an invalid download URL")
    return download_url


def download_statcan_table(
    pid: str | int,
    output_path: str | PathLike[str],
    *,
    language: str = "en",
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Discover and stream a complete StatCan table ZIP to Bronze storage."""

    client = session or requests
    download_url = get_table_download_url(
        pid, language=language, session=session, timeout=timeout
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.part")

    try:
        with client.get(download_url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        output.write(chunk)
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise ValueError("Downloaded an empty StatCan table")
        if not _is_zip_file(temporary):
            raise ValueError("StatCan full-table download is not a valid ZIP file")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    return destination


def _is_zip_file(path: Path) -> bool:
    try:
        with ZipFile(path) as archive:
            return archive.testzip() is None
    except BadZipFile:
        return False


def extract_statcan_table(
    zip_path: str | PathLike[str],
    output_dir: str | PathLike[str] | None = None,
    *,
    csv_filename: str | None = None,
) -> Path:
    """Extract the data CSV (not its metadata CSV) from a StatCan ZIP."""

    source = Path(zip_path)
    destination_dir = Path(output_dir) if output_dir else source.parent
    destination_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(source) as archive:
        csv_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
            and "metadata" not in PurePosixPath(name).name.lower()
        ]
        if csv_filename is not None:
            matches = [
                name
                for name in csv_members
                if PurePosixPath(name).name == csv_filename
            ]
        else:
            matches = csv_members
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one StatCan data CSV in the ZIP; "
                f"found {len(matches)}"
            )

        member = matches[0]
        filename = PurePosixPath(member).name
        destination = destination_dir / filename
        with archive.open(member) as source_file, destination.open("wb") as output:
            while chunk := source_file.read(1024 * 1024):
                output.write(chunk)
    return destination


def read_statcan_table(
    path: str | PathLike[str],
    **read_csv_options: Any,
) -> pd.DataFrame:
    """Read an extracted StatCan CSV while preserving its source columns."""

    options: dict[str, Any] = {"low_memory": False}
    options.update(read_csv_options)
    return pd.read_csv(path, **options)


def _require_columns(df: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(df.columns)
    if missing:
        raise ValueError(f"StatCan table is missing columns: {sorted(missing)}")


def _select(df: pd.DataFrame, criteria: Mapping[str, str]) -> pd.DataFrame:
    _require_columns(df, set(criteria) | {"REF_DATE", "VALUE"})
    selected = pd.Series(True, index=df.index)
    for column, value in criteria.items():
        selected &= df[column].astype("string").str.strip().eq(value)
    result = df.loc[selected]
    if result.empty:
        details = ", ".join(f"{key}={value!r}" for key, value in criteria.items())
        raise ValueError(f"No StatCan observations matched {details}")
    return result


def _standardise(selected: pd.DataFrame, series_id: str) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "date": pd.to_datetime(selected["REF_DATE"], errors="coerce"),
            "series_id": series_id,
            "value": pd.to_numeric(selected["VALUE"], errors="coerce"),
        }
    )
    return result.sort_values("date").reset_index(drop=True)


def transform_cpi(df: pd.DataFrame) -> pd.DataFrame:
    """Select Canada's monthly all-items CPI index level."""

    selected = _select(
        df, {"GEO": "Canada", "Products and product groups": "All-items"}
    )
    return _standardise(selected, "CAN_CPI_ALL")


def transform_labour(df: pd.DataFrame) -> pd.DataFrame:
    """Select four Canada-wide, age 15+, seasonally adjusted labour levels."""

    gender_column = "Gender" if "Gender" in df.columns else "Sex"
    gender_values = {
        "Total - Gender",
        "Total, gender",
        "Total, all persons",
        "Both sexes",
    }
    seasonal_column = "Data type" if "Data type" in df.columns else "Statistics"
    _require_columns(
        df,
        {
            "REF_DATE",
            "VALUE",
            "GEO",
            gender_column,
            "Age group",
            seasonal_column,
            "Labour force characteristics",
        },
    )
    selected = df[
        df["GEO"].eq("Canada")
        & df[gender_column].isin(gender_values)
        & df["Age group"].isin({"15 years and over", "15 years and older"})
        & df[seasonal_column].eq("Seasonally adjusted")
        & df["Labour force characteristics"].isin(LABOUR_SERIES)
    ].copy()

    # In the current table schema, "Statistics" describes the observation
    # (Estimate) while "Data type" carries the seasonal-adjustment dimension.
    if "Data type" in df.columns and "Statistics" in df.columns:
        selected = selected[selected["Statistics"].eq("Estimate")].copy()
    if selected.empty:
        raise ValueError("No observations matched the requested labour series")

    selected["series_id"] = selected["Labour force characteristics"].map(
        LABOUR_SERIES
    )
    selected["date"] = pd.to_datetime(selected["REF_DATE"], errors="coerce")
    selected["value"] = pd.to_numeric(selected["VALUE"], errors="coerce")

    # Rates are published as percentages; Silver stores economic rates as decimals.
    rate_ids = {"CAN_UNEMP_RATE", "CAN_PARTICIPATION_RATE"}
    selected.loc[selected["series_id"].isin(rate_ids), "value"] /= 100
    return (
        selected[STANDARD_COLUMNS]
        .sort_values(["date", "series_id"])
        .reset_index(drop=True)
    )


def _gdp_criteria(df: pd.DataFrame) -> dict[str, str]:
    industry_column = next(
        (
            column
            for column in df.columns
            if column.startswith("North American Industry Classification System")
        ),
        None,
    )
    if industry_column is None:
        raise ValueError("StatCan GDP table has no NAICS industry column")

    industry_values = (
        df[industry_column]
        .dropna()
        .astype("string")
        .str.strip()
    )
    all_industries = next(
        (
            value
            for value in industry_values.unique()
            if value == "All industries"
            or value.startswith("All industries [")
        ),
        None,
    )
    if all_industries is None:
        raise ValueError("StatCan GDP table has no All industries member")

    return {
        "GEO": "Canada",
        industry_column: all_industries,
        "Prices": "Chained (2017) dollars",
        "Seasonal adjustment": "Seasonally adjusted at annual rates",
    }


def transform_gdp(df: pd.DataFrame) -> pd.DataFrame:
    """Select Canada's all-industries monthly real GDP published level."""

    return _standardise(_select(df, _gdp_criteria(df)), "CAN_REAL_GDP")


def transform_realtime_gdp(df: pd.DataFrame) -> pd.DataFrame:
    """Select real GDP releases while retaining observation and vintage dates."""

    vintage_column = next(
        (
            column
            for column in df.columns
            if (
                "release" in column.casefold()
                or "vintage" in column.casefold()
            )
            and column != "REF_DATE"
        ),
        None,
    )

    if vintage_column is None:
        raise ValueError(
            "Real-time GDP table has no recognized release/vintage date column. "
            f"Available columns: {df.columns.tolist()}"
        )

    selected = _select(df, _gdp_criteria(df))

    result = pd.DataFrame(
        {
            "observation_date": pd.to_datetime(
                selected["REF_DATE"], errors="coerce"
            ),
            "vintage_date": pd.to_datetime(
                selected[vintage_column], errors="coerce"
            ),
            "series_id": "CAN_REAL_GDP",
            "value": pd.to_numeric(selected["VALUE"], errors="coerce"),
        }
    )

    return result.sort_values(
        ["observation_date", "vintage_date"]
    ).reset_index(drop=True)


def validate_monthly_series(
    df: pd.DataFrame,
    expected_series_ids: set[str],
) -> None:
    """Validate hard invariants shared by ordinary monthly Silver series."""

    if list(df.columns) != STANDARD_COLUMNS or df.empty:
        raise ValueError("Expected non-empty date/series_id/value monthly data")
    if set(df["series_id"].dropna().unique()) != expected_series_ids:
        raise ValueError("Monthly data contains unexpected or missing series IDs")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError("Monthly dates must use a datetime dtype")
    if df[["date", "series_id", "value"]].isna().any().any():
        raise ValueError("Monthly data contains null dates, series IDs, or values")
    if (df["value"] <= 0).any():
        raise ValueError("Monthly data contains non-positive values")
    if df.duplicated(["date", "series_id"]).any():
        raise ValueError("Monthly data contains duplicate observations")
    for series_id, series in df.groupby("series_id", sort=False):
        dates = series["date"]
        if not dates.is_monotonic_increasing:
            raise ValueError(f"Dates are not increasing for {series_id}")
        if not dates.dt.is_month_start.all():
            raise ValueError(f"Dates are not monthly period starts for {series_id}")
        periods = dates.dt.to_period("M")
        if periods.duplicated().any():
            raise ValueError(f"Duplicate monthly observations for {series_id}")


def validate_cpi(df: pd.DataFrame) -> None:
    """Validate the Canada all-items CPI Silver table."""

    validate_monthly_series(df, {"CAN_CPI_ALL"})


def validate_labour(df: pd.DataFrame) -> None:
    """Validate the selected Canada labour-market Silver series."""

    validate_monthly_series(df, set(LABOUR_SERIES.values()))


def validate_gdp(df: pd.DataFrame) -> None:
    """Validate the current Canada real GDP Silver table."""

    validate_monthly_series(df, {"CAN_REAL_GDP"})


def validate_realtime_gdp(df: pd.DataFrame) -> None:
    """Validate real-time GDP without collapsing its vintage dimension."""

    if list(df.columns) != REALTIME_COLUMNS or df.empty:
        raise ValueError("Expected non-empty real-time GDP Silver data")
    if set(df["series_id"].dropna().unique()) != {"CAN_REAL_GDP"}:
        raise ValueError("Real-time GDP contains an unexpected series ID")
    if df[REALTIME_COLUMNS].isna().any().any() or (df["value"] <= 0).any():
        raise ValueError("Real-time GDP contains null or non-positive values")
    if df.duplicated(["observation_date", "vintage_date", "series_id"]).any():
        raise ValueError("Real-time GDP contains duplicate vintage observations")


def save_statcan_table(
    df: pd.DataFrame, output_path: str | PathLike[str]
) -> Path:
    """Write a transformed StatCan table to a Silver Parquet artifact."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(destination, index=False)
    return destination