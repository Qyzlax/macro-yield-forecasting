"""
Runs modules to collect bronze data and transform it into silver data
Author: Nicholas Vergara
Last Updated: August 20, 2026
"""
from datetime import UTC, datetime
from pathlib import Path

from macro_yield_forecasting.data.boc import (
    download_zero_curve,
    read_zero_curve,
    save_metadata,
    save_zero_curve,
    transform_zero_curve,
)
from macro_yield_forecasting.data.validation import validate_zero_curve

ZERO_CURVE_URL = "https://www.bankofcanada.ca/stats/results/csv"

BRONZE_PATH = Path(
    "data/bronze/zero_curve.csv"
)

SILVER_PATH = Path(
    "data/silver/zero_curve.parquet"
)
METADATA_PATH = SILVER_PATH.with_suffix(".metadata.json")


def main() -> None:
    print("Downloading Bank of Canada zero curve...")
    bronze_path = download_zero_curve(
        ZERO_CURVE_URL,
        BRONZE_PATH,
    )
    retrieved_at_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    print("Downloaded raw data.\n")

    print("Transforming...")
    wide = read_zero_curve(bronze_path)
    zero_curve = transform_zero_curve(wide)
    print(f"Rows: {len(zero_curve):,}")
    print(f"Dates: {zero_curve['date'].nunique():,}")
    print(f"Maturities: {zero_curve['maturity_years'].nunique():,}\n")

    print("Validating...")
    validation = validate_zero_curve(zero_curve)
    print("No duplicate keys.")
    print(
        "Maturity range: "
        f"{validation.minimum_maturity_years:.2f}–"
        f"{validation.maximum_maturity_years:.2f} years."
    )
    print(f"Missing yields: {validation.missing_yield_percentage:.1f}%.\n")

    silver_path = save_zero_curve(
        zero_curve,
        SILVER_PATH,
    )
    metadata_path = save_metadata(
        {
            "source": "Bank of Canada",
            "retrieved_at_utc": retrieved_at_utc,
            "source_url": ZERO_CURVE_URL,
            "raw_filename": bronze_path.name,
            "row_count": len(zero_curve),
        },
        METADATA_PATH,
    )
    print(f"Saved:\n{silver_path}\n{metadata_path}")


if __name__ == "__main__":
    main()
