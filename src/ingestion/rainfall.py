# ==========================================================
# AGRIINTEL AI
# CHIRPS v3 Rainfall Ingestion Pipeline
# ==========================================================
#
# Purpose:
#   Download monthly CHIRPS v3 rainfall data and aggregate
#   rainfall to AgriIntel administrative units.
#
# Prototype:
#   Kenya - ADM1 counties
#
# Source:
#   Climate Hazards Center (CHC), UC Santa Barbara
#   CHIRPS v3
#
# Outputs:
#   data/raw/rainfall/
#   data/processed/rainfall/
#
# ==========================================================

from pathlib import Path
from datetime import datetime
import gzip
import shutil

import geopandas as gpd
import pandas as pd
import numpy as np
import requests
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_geom


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "rainfall"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "rainfall"

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "ken_adm1.gpkg"
)

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"
ISO3 = "KEN"

START_YEAR = 2000

# Current year will automatically be attempted.
END_YEAR = datetime.now().year

SOURCE = "CHIRPS v3"
INDICATOR = "rainfall"
UNIT = "mm"


# ==========================================================
# CHIRPS v3 URL CONFIGURATION
# ==========================================================

# CHIRPS v3 monthly Africa GeoTIFF archive.
#
# CHC directory structures occasionally evolve, so the
# downloader below is deliberately isolated from the rest
# of the processing pipeline.

CHIRPS_BASE_URL = (
    "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/"
    "monthly/global/tifs/"
)


# ==========================================================
# DOWNLOAD FILE
# ==========================================================

def download_file(
    url: str,
    output_file: Path
) -> bool:
    """
    Download a file if it does not already exist.

    Returns
    -------
    bool
        True if file exists/download succeeded.
        False if remote file was unavailable.
    """

    if output_file.exists():

        print(
            f"   ✓ Already downloaded: "
            f"{output_file.name}"
        )

        return True

    try:

        response = requests.get(
            url,
            stream=True,
            timeout=120
        )

        if response.status_code == 404:

            print(
                f"   ⚠ Not available: "
                f"{output_file.name}"
            )

            return False

        response.raise_for_status()

        with open(output_file, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if chunk:
                    file.write(chunk)

        print(
            f"   ↓ Downloaded: "
            f"{output_file.name}"
        )

        return True

    except requests.RequestException as error:

        print(
            f"   ⚠ Download failed: "
            f"{output_file.name}"
        )

        print(
            f"     {error}"
        )

        return False


# ==========================================================
# DECOMPRESS GZIP
# ==========================================================

def decompress_gzip(
    gzip_file: Path
) -> Path:
    """
    Decompress .gz GeoTIFF.

    Returns
    -------
    Path
        Path to decompressed TIFF.
    """

    tif_file = gzip_file.with_suffix("")

    if tif_file.exists():
        return tif_file

    print(
        f"   📦 Decompressing: "
        f"{gzip_file.name}"
    )

    with gzip.open(
        gzip_file,
        "rb"
    ) as source:

        with open(
            tif_file,
            "wb"
        ) as destination:

            shutil.copyfileobj(
                source,
                destination
            )

    return tif_file


# ==========================================================
# BUILD CHIRPS FILE NAME
# ==========================================================

def build_chirps_filename(
    year: int,
    month: int
) -> str:
    """
    Build CHIRPS v3 monthly GeoTIFF filename.

    Example
    -------
    chirps-v3.0.2025.01.tif
    """

    return (
        f"chirps-v3.0."
        f"{year}."
        f"{month:02d}."
        f"tif"
    )


# ==========================================================
# DOWNLOAD MONTHLY CHIRPS
# ==========================================================

def download_chirps_month(
    year: int,
    month: int
) -> Path | None:
    """
    Download one monthly CHIRPS v3 GeoTIFF.

    Returns
    -------
    Path or None
        TIFF path if successful.
    """

    filename = build_chirps_filename(
        year,
        month
    )

    url = CHIRPS_BASE_URL + filename

    tif_file = RAW_DIR / filename

    success = download_file(
        url=url,
        output_file=tif_file
    )

    if not success:
        return None

    return tif_file


# ==========================================================
# LOAD ADMINISTRATIVE BOUNDARIES
# ==========================================================

def load_boundaries() -> gpd.GeoDataFrame:
    """
    Load processed Kenya ADM1 boundaries.
    """

    if not BOUNDARY_FILE.exists():

        raise FileNotFoundError(
            "\nKenya ADM1 boundary file was not found:\n"
            f"{BOUNDARY_FILE}\n\n"
            "Run src/ingestion/boundaries.py first."
        )

    print("\n🌍 Loading Kenya ADM1 boundaries...")

    gdf = gpd.read_file(
        BOUNDARY_FILE
    )

    if gdf.empty:

        raise ValueError(
            "Kenya ADM1 boundary dataset is empty."
        )

    if "adm1_name" not in gdf.columns:

        raise ValueError(
            "Column 'adm1_name' was not found "
            "in the ADM1 boundary dataset."
        )

    print(
        f"   ✓ Loaded {len(gdf)} administrative units"
    )

    return gdf


# ==========================================================
# EXTRACT COUNTY RAINFALL
# ==========================================================

def extract_county_rainfall(
    raster_file: Path,
    boundaries: gpd.GeoDataFrame,
    date: pd.Timestamp
) -> pd.DataFrame:
    """
    Extract mean rainfall for every ADM1 polygon.

    CHIRPS monthly rasters represent monthly rainfall
    accumulation in millimetres.

    Parameters
    ----------
    raster_file:
        CHIRPS GeoTIFF.

    boundaries:
        Kenya ADM1 GeoDataFrame.

    date:
        Month represented by raster.

    Returns
    -------
    DataFrame
    """

    records = []

    with rasterio.open(
        raster_file
    ) as src:

        raster_crs = src.crs

        nodata = src.nodata

        for _, row in boundaries.iterrows():

            adm1_name = row["adm1_name"]

            geometry = row.geometry

            # ----------------------------------------------
            # Transform polygon into raster CRS
            # ----------------------------------------------

            geometry_json = (
                geometry.__geo_interface__
            )

            if (
                boundaries.crs is not None
                and raster_crs is not None
                and boundaries.crs != raster_crs
            ):

                geometry_json = transform_geom(
                    boundaries.crs,
                    raster_crs,
                    geometry_json
                )

            try:

                out_image, _ = mask(
                    src,
                    [geometry_json],
                    crop=True,
                    filled=False
                )

            except ValueError:

                print(
                    f"   ⚠ No raster overlap: "
                    f"{adm1_name}"
                )

                continue

            data = out_image[0]

            # ----------------------------------------------
            # Handle masked raster
            # ----------------------------------------------

            if np.ma.isMaskedArray(data):

                values = data.compressed()

            else:

                values = data.flatten()

            # ----------------------------------------------
            # Remove invalid values
            # ----------------------------------------------

            values = values[
                np.isfinite(values)
            ]

            if nodata is not None:

                values = values[
                    values != nodata
                ]

            # CHIRPS precipitation cannot be negative.
            values = values[
                values >= 0
            ]

            # ----------------------------------------------
            # Calculate county mean
            # ----------------------------------------------

            if len(values) == 0:

                rainfall = np.nan

            else:

                rainfall = float(
                    np.mean(values)
                )

            records.append(
                {
                    "country": COUNTRY,
                    "iso3": ISO3,
                    "adm1_name": adm1_name,
                    "date": date,
                    "indicator": INDICATOR,
                    "value": rainfall,
                    "unit": UNIT,
                    "source": SOURCE
                }
            )

    return pd.DataFrame(
        records
    )


# ==========================================================
# VALIDATE MONTH
# ==========================================================

def validate_month(
    df: pd.DataFrame,
    date: pd.Timestamp
) -> None:
    """
    Basic monthly validation.
    """

    expected_units = 47

    actual_units = (
        df["adm1_name"]
        .nunique()
    )

    missing_values = (
        df["value"]
        .isna()
        .sum()
    )

    if actual_units != expected_units:

        print(
            f"   ⚠ {date:%Y-%m}: "
            f"{actual_units} ADM1 units "
            f"(expected {expected_units})"
        )

    if missing_values > 0:

        print(
            f"   ⚠ {date:%Y-%m}: "
            f"{missing_values} missing values"
        )


# ==========================================================
# PROCESS ONE MONTH
# ==========================================================

def process_month(
    year: int,
    month: int,
    boundaries: gpd.GeoDataFrame
) -> pd.DataFrame | None:
    """
    Download and process one month.
    """

    date = pd.Timestamp(
        year=year,
        month=month,
        day=1
    )

    print(
        f"\n🌧 Processing {date:%Y-%m}"
    )

    raster_file = download_chirps_month(
        year=year,
        month=month
    )

    if raster_file is None:
        return None

    df = extract_county_rainfall(
        raster_file=raster_file,
        boundaries=boundaries,
        date=date
    )

    validate_month(
        df=df,
        date=date
    )

    print(
        f"   ✓ Processed "
        f"{df['adm1_name'].nunique()} counties"
    )

    return df


# ==========================================================
# SAVE PROCESSED DATA
# ==========================================================

def save_processed_data(
    df: pd.DataFrame
) -> Path:
    """
    Save standardized rainfall dataset.
    """

    output_file = (
        PROCESSED_DIR
        / "kenya_chirps_monthly_adm1.csv"
    )

    df = df.sort_values(
        [
            "adm1_name",
            "date"
        ]
    ).reset_index(
        drop=True
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        "\n💾 Processed rainfall saved:"
    )

    print(
        f"   {output_file}"
    )

    return output_file


# ==========================================================
# SAVE EXCEL COPY
# ==========================================================

def save_excel_copy(
    df: pd.DataFrame
) -> Path:
    """
    Save Excel copy for easy inspection during
    prototype development.
    """

    output_file = (
        PROCESSED_DIR
        / "kenya_chirps_monthly_adm1.xlsx"
    )

    df.to_excel(
        output_file,
        index=False
    )

    print(
        "💾 Excel inspection copy saved:"
    )

    print(
        f"   {output_file}"
    )

    return output_file


# ==========================================================
# VALIDATE FINAL DATASET
# ==========================================================

def validate_final_dataset(
    df: pd.DataFrame
) -> None:
    """
    Print final validation summary.
    """

    print("\n==========================================")
    print("RAINFALL DATASET VALIDATION")
    print("==========================================")

    print(
        f"Records: {len(df):,}"
    )

    print(
        f"ADM1 units: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"Start date: "
        f"{df['date'].min():%Y-%m}"
    )

    print(
        f"End date: "
        f"{df['date'].max():%Y-%m}"
    )

    print(
        f"Missing rainfall values: "
        f"{df['value'].isna().sum():,}"
    )

    print(
        f"Minimum rainfall: "
        f"{df['value'].min():.2f} mm"
    )

    print(
        f"Maximum rainfall: "
        f"{df['value'].max():.2f} mm"
    )

    print("\nCounties:")

    counties = (
        df["adm1_name"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    for county in counties:
        print(
            f"   - {county}"
        )

    print("==========================================\n")


# ==========================================================
# MAIN RAINFALL INGESTION PIPELINE
# ==========================================================

def ingest_rainfall(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR
) -> pd.DataFrame:
    """
    Complete CHIRPS rainfall ingestion pipeline.

    Workflow
    --------
    1. Load ADM1 boundaries
    2. Download monthly CHIRPS rasters
    3. Extract rainfall by ADM1
    4. Standardize output
    5. Validate
    6. Save CSV and Excel
    """

    print("\n==========================================")
    print("AGRIINTEL RAINFALL INGESTION")
    print("==========================================")

    print(
        f"Country: {COUNTRY}"
    )

    print(
        f"Source:  {SOURCE}"
    )

    print(
        f"Period:  {start_year} - {end_year}"
    )

    print("==========================================")

    boundaries = load_boundaries()

    results = []

    current_date = pd.Timestamp.today()

    for year in range(
        start_year,
        end_year + 1
    ):

        for month in range(
            1,
            13
        ):

            # ----------------------------------------------
            # Do not attempt future months
            # ----------------------------------------------

            date = pd.Timestamp(
                year=year,
                month=month,
                day=1
            )

            if date > current_date:
                continue

            df_month = process_month(
                year=year,
                month=month,
                boundaries=boundaries
            )

            if (
                df_month is not None
                and not df_month.empty
            ):

                results.append(
                    df_month
                )

    if not results:

        raise RuntimeError(
            "\nNo CHIRPS rainfall data were processed.\n"
            "Check the CHIRPS download URL and "
            "internet connection."
        )

    rainfall = pd.concat(
        results,
        ignore_index=True
    )

    # ------------------------------------------------------
    # Remove duplicates
    # ------------------------------------------------------

    rainfall = rainfall.drop_duplicates(
        subset=[
            "iso3",
            "adm1_name",
            "date",
            "indicator"
        ]
    )

    # ------------------------------------------------------
    # Final validation
    # ------------------------------------------------------

    validate_final_dataset(
        rainfall
    )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    save_processed_data(
        rainfall
    )

    save_excel_copy(
        rainfall
    )

    print("\n==========================================")
    print("✅ RAINFALL INGESTION COMPLETE")
    print("==========================================\n")

    return rainfall


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    rainfall = ingest_rainfall(
        start_year=2000,
        end_year=datetime.now().year
    )

    print(
        rainfall.tail(20)
    )