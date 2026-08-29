"""Collect Bronze data and transform it into validated Silver data.

Author: Nicholas Vergara
Last Updated: August 28, 2026
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from sys import exit
from tempfile import TemporaryDirectory
from time import sleep

import pandas as pd

from macro_yield_forecasting.data.boc import (
    download_boc_series,
    download_zero_curve,
    read_zero_curve,
    save_boc_series,
    save_metadata,
    save_zero_curve,
    transform_boc_series,
    transform_zero_curve,
)
from macro_yield_forecasting.data.statcan import (
    STATCAN_TABLES,
    download_statcan_table,
    extract_statcan_table,
    read_statcan_table,
    save_statcan_table,
    transform_cpi,
    transform_gdp,
    transform_labour,
    transform_realtime_gdp,
    validate_cpi,
    validate_gdp,
    validate_labour,
    validate_realtime_gdp,
)
from macro_yield_forecasting.data.validation import validate_zero_curve

ZERO_CURVE_URL = "https://www.bankofcanada.ca/stats/results/csv"
ZERO_CURVE_BRONZE_PATH = Path("data/bronze/boc/zero_curve.csv")
ZERO_CURVE_SILVER_PATH = Path("data/silver/boc/zero_curve.parquet")

BOC_SERIES_CODE = "V39079"
BOC_SERIES_ID = "CAN_POLICY_RATE"
BOC_SERIES_SILVER_PATH = Path("data/silver/boc/policy_rate.parquet")

MAX_INGESTION_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 10


@dataclass(frozen=True)
class StatCanIngestion:
    """Configuration for one StatCan Bronze-to-Silver pipeline."""

    name: str
    pid: str
    transformer: Callable[[pd.DataFrame], pd.DataFrame]
    validator: Callable[[pd.DataFrame], None]

    @property
    def bronze_path(self) -> Path:
        return Path(
            "data/bronze/statcan",
            self.name,
            f"{self.pid}-eng.zip",
        )

    @property
    def silver_path(self) -> Path:
        return Path("data/silver/statcan", f"{self.name}.parquet")


@dataclass(frozen=True)
class IngestionTask:
    """A named ingestion operation that can be placed in the retry queue."""

    name: str
    action: Callable[[], None]


STATCAN_INGESTIONS = (
    StatCanIngestion(
        "cpi", STATCAN_TABLES["cpi"], transform_cpi, validate_cpi
    ),
    StatCanIngestion(
        "labour",
        STATCAN_TABLES["labour"],
        transform_labour,
        validate_labour,
    ),
    StatCanIngestion(
        "gdp", STATCAN_TABLES["gdp"], transform_gdp, validate_gdp
    ),
    StatCanIngestion(
        "gdp_realtime",
        STATCAN_TABLES["gdp_realtime"],
        transform_realtime_gdp,
        validate_realtime_gdp,
    ),
)


def _retrieved_at_utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def ingest_zero_curve() -> None:
    """Ingest and validate the Bank of Canada zero curve."""

    print("Downloading Bank of Canada zero curve...")
    bronze_path = download_zero_curve(
        ZERO_CURVE_URL,
        ZERO_CURVE_BRONZE_PATH,
    )
    retrieved_at_utc = _retrieved_at_utc()

    zero_curve = transform_zero_curve(read_zero_curve(bronze_path))
    validation = validate_zero_curve(zero_curve)
    silver_path = save_zero_curve(zero_curve, ZERO_CURVE_SILVER_PATH)
    metadata_path = save_metadata(
        {
            "source": "Bank of Canada",
            "retrieved_at_utc": retrieved_at_utc,
            "source_url": ZERO_CURVE_URL,
            "raw_filename": bronze_path.name,
            "row_count": len(zero_curve),
        },
        silver_path.with_suffix(".metadata.json"),
    )

    print(
        f"  Rows: {len(zero_curve):,}; "
        f"dates: {zero_curve['date'].nunique():,}; "
        f"maturities: {zero_curve['maturity_years'].nunique():,}"
    )
    print(
        "  Maturity range: "
        f"{validation.minimum_maturity_years:.2f}–"
        f"{validation.maximum_maturity_years:.2f} years; "
        f"missing yields: {validation.missing_yield_percentage:.1f}%"
    )
    print(f"  Saved: {silver_path}\n  Metadata: {metadata_path}\n")


def ingest_boc_policy_rate() -> None:
    """Ingest the Bank of Canada target overnight-rate series."""

    print(f"Downloading Bank of Canada series {BOC_SERIES_CODE}...")
    bronze_path = download_boc_series(BOC_SERIES_CODE)
    retrieved_at_utc = _retrieved_at_utc()
    policy_rate = transform_boc_series(
        bronze_path,
        BOC_SERIES_CODE,
        BOC_SERIES_ID,
    )
    _validate_boc_series(policy_rate, BOC_SERIES_ID)
    silver_path = save_boc_series(policy_rate, BOC_SERIES_SILVER_PATH)
    metadata_path = save_metadata(
        {
            "source": "Bank of Canada Valet API",
            "retrieved_at_utc": retrieved_at_utc,
            "series_code": BOC_SERIES_CODE,
            "series_id": BOC_SERIES_ID,
            "raw_filename": bronze_path.name,
            "row_count": len(policy_rate),
        },
        silver_path.with_suffix(".metadata.json"),
    )
    print(f"  Rows: {len(policy_rate):,}")
    print(f"  Saved: {silver_path}\n  Metadata: {metadata_path}\n")


def _validate_boc_series(df: pd.DataFrame, expected_series_id: str) -> None:
    """Validate the common Silver invariants for a BoC Valet series."""

    if df.empty:
        raise ValueError(f"BoC series {expected_series_id} contains no observations")
    if list(df.columns) != ["date", "series_id", "value"]:
        raise ValueError("BoC series has unexpected Silver columns")
    if set(df["series_id"].dropna().unique()) != {expected_series_id}:
        raise ValueError("BoC series contains an unexpected series ID")
    if df.isna().any().any():
        raise ValueError("BoC series contains null observations")
    if not df["date"].is_monotonic_increasing:
        raise ValueError("BoC series dates are not increasing")
    if df["date"].duplicated().any():
        raise ValueError("BoC series contains duplicate dates")


def ingest_statcan_table(config: StatCanIngestion) -> None:
    """Run discovery, download, extraction, transform, and validation."""

    print(f"Downloading Statistics Canada {config.name} table {config.pid}...")
    bronze_path = download_statcan_table(config.pid, config.bronze_path)
    retrieved_at_utc = _retrieved_at_utc()

    # The source ZIP is canonical Bronze; the potentially large CSV is only an
    # intermediate artifact and is removed after the Silver file is written.
    with TemporaryDirectory(prefix=f"statcan-{config.name}-") as temp_dir:
        csv_path = extract_statcan_table(bronze_path, temp_dir)
        source = read_statcan_table(csv_path)
        silver = config.transformer(source)

    config.validator(silver)
    silver_path = save_statcan_table(silver, config.silver_path)
    metadata_path = save_metadata(
        {
            "source": "Statistics Canada",
            "retrieved_at_utc": retrieved_at_utc,
            "pid": config.pid,
            "raw_filename": bronze_path.name,
            "row_count": len(silver),
        },
        silver_path.with_suffix(".metadata.json"),
    )
    print(f"  Rows: {len(silver):,}")
    print(f"  Saved: {silver_path}\n  Metadata: {metadata_path}\n")


def run_with_retries(
    tasks: list[IngestionTask],
    *,
    max_attempts: int = MAX_INGESTION_ATTEMPTS,
    retry_delay_seconds: float = RETRY_DELAY_SECONDS,
) -> dict[str, Exception]:
    """Run all tasks, deferring failures until the next retry pass.

    Successful tasks leave the queue and are not run again. The returned
    mapping contains only tasks that still failed on their final attempt.
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one")

    pending = list(tasks)
    errors: dict[str, Exception] = {}

    for attempt in range(1, max_attempts + 1):
        failed: list[IngestionTask] = []
        errors = {}

        for task in pending:
            try:
                task.action()
            except Exception as error:  # noqa: BLE001
                errors[task.name] = error
                failed.append(task)
                if attempt < max_attempts:
                    print(
                        f"WARNING: {task.name} failed on attempt "
                        f"{attempt}/{max_attempts}: "
                        f"{type(error).__name__}: {error}"
                    )
                    print("  Deferred until the next retry pass.\n")

        pending = failed
        if not pending:
            return {}
        if attempt < max_attempts and retry_delay_seconds > 0:
            names = ", ".join(task.name for task in pending)
            print(
                f"Retrying deferred datasets in {retry_delay_seconds:g} "
                f"seconds: {names}\n"
            )
            sleep(retry_delay_seconds)

    print("Ingestion completed with persistent failures:")
    for task in pending:
        error = errors[task.name]
        print(
            f"  FAILED: {task.name} after {max_attempts} attempts — "
            f"{type(error).__name__}: {error}"
        )
    return errors


def main() -> dict[str, Exception]:
    tasks = [
        IngestionTask("Bank of Canada zero curve", ingest_zero_curve),
        IngestionTask("Bank of Canada V39079", ingest_boc_policy_rate),
        *[
            IngestionTask(
                f"Statistics Canada {config.name} ({config.pid})",
                partial(ingest_statcan_table, config),
            )
            for config in STATCAN_INGESTIONS
        ],
    ]
    return run_with_retries(tasks)


if __name__ == "__main__":
    exit(1 if main() else 0)
