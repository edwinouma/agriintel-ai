# ==========================================================
# AGRIINTEL AI
# MODIS Monthly NDVI Ingestion Pipeline
# ==========================================================
#
# Purpose:
#   Search, download, read, and aggregate monthly
#   MODIS NDVI to AgriIntel administrative units.
#
# Prototype:
#   Kenya - ADM1 counties
#
# Product:
#   MOD13C2 Collection 6.1
#
# Dataset:
#   Terra Vegetation Indices Monthly L3 Global
#   0.05 Degree CMG
#
# Access:
#   NASA Earthdata via earthaccess
#
# HDF reader:
#   pyhdf
#
# Outputs:
#   data/raw/vegetation/
#   data/processed/vegetation/
#
# Standardized output:
#   country
#   iso3
#   adm1_name
#   date
#   indicator
#   value
#   unit
#   source
#
# ==========================================================


from pathlib import Path
from datetime import datetime
import warnings

import earthaccess
import geopandas as gpd
import numpy as np
import pandas as pd

from pyhdf.SD import SD, SDC

from rasterio.features import geometry_mask
from rasterio.transform import from_origin


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "vegetation"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vegetation"
)

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "ken_adm1.gpkg"
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"

ISO3 = "KEN"

START_YEAR = 2000

END_YEAR = datetime.now().year

SOURCE = "NASA MODIS MOD13C2 Collection 6.1"

PRODUCT_SHORT_NAME = "MOD13C2"

VERSION = "061"

INDICATOR = "ndvi"

UNIT = "index"

EXPECTED_ADM1_UNITS = 47


# ==========================================================
# MOD13C2 GRID CONFIGURATION
# ==========================================================
#
# MOD13C2 is a global Climate Modeling Grid product.
#
# Nominal resolution:
#     0.05 degrees
#
# Global extent:
#     longitude: -180 to 180
#     latitude:   -90 to 90
#
# Expected grid:
#     7200 columns
#     3600 rows
#
# ==========================================================

EXPECTED_WIDTH = 7200

EXPECTED_HEIGHT = 3600

GLOBAL_LEFT = -180.0

GLOBAL_TOP = 90.0

PIXEL_SIZE = 0.05


# ==========================================================
# NDVI CONFIGURATION
# ==========================================================
#
# MOD13C2 NDVI is stored as scaled integer values.
#
# Standard scale factor:
#
#     0.0001
#
# Physical NDVI:
#
#     -1 <= NDVI <= 1
#
# ==========================================================

DEFAULT_NDVI_SCALE_FACTOR = 0.0001

DEFAULT_FILL_VALUE = -3000

VALID_STORED_MIN = -2000

VALID_STORED_MAX = 10000

NDVI_MIN = -1.0

NDVI_MAX = 1.0


# ==========================================================
# EARTHDATA AUTHENTICATION
# ==========================================================

def authenticate_earthdata():
    """
    Authenticate with NASA Earthdata.

    The script first attempts stored credentials.
    If they are unavailable, interactive login is used.

    Credentials are never stored directly in this script.
    """

    print(
        "\n🔐 Authenticating with NASA Earthdata..."
    )

    # ------------------------------------------------------
    # Try .netrc / persisted credentials first
    # ------------------------------------------------------

    try:

        auth = earthaccess.login(
            strategy="netrc"
        )

        if auth.authenticated:

            print(
                "   ✓ Earthdata authentication successful"
            )

            return auth

    except Exception:

        pass

    # ------------------------------------------------------
    # Interactive login if required
    # ------------------------------------------------------

    print(
        "   ℹ Opening interactive Earthdata login..."
    )

    auth = earthaccess.login(
        strategy="interactive",
        persist=True
    )

    if not auth.authenticated:

        raise RuntimeError(
            "\nNASA Earthdata authentication failed."
        )

    print(
        "   ✓ Earthdata authentication successful"
    )

    return auth


# ==========================================================
# LOAD ADMINISTRATIVE BOUNDARIES
# ==========================================================

def load_boundaries() -> gpd.GeoDataFrame:
    """
    Load processed Kenya ADM1 boundaries.

    Boundaries are converted to EPSG:4326 because
    MOD13C2 CMG is represented here as a regular
    geographic latitude/longitude grid.
    """

    if not BOUNDARY_FILE.exists():

        raise FileNotFoundError(
            "\nKenya ADM1 boundary file was not found:\n"
            f"{BOUNDARY_FILE}\n\n"
            "Run src/ingestion/boundaries.py first."
        )

    print(
        "\n🌍 Loading Kenya ADM1 boundaries..."
    )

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

    # ------------------------------------------------------
    # Remove missing / empty geometries
    # ------------------------------------------------------

    gdf = gdf[
        gdf.geometry.notna()
    ].copy()

    gdf = gdf[
        ~gdf.geometry.is_empty
    ].copy()

    # ------------------------------------------------------
    # Ensure WGS84
    # ------------------------------------------------------

    if gdf.crs is None:

        raise ValueError(
            "ADM1 boundary dataset has no CRS."
        )

    gdf = gdf.to_crs(
        "EPSG:4326"
    )

    print(
        f"   ✓ Loaded {len(gdf)} administrative units"
    )

    if len(gdf) != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected {EXPECTED_ADM1_UNITS} "
            f"Kenya ADM1 units"
        )

    return gdf


# ==========================================================
# SEARCH MODIS MONTH
# ==========================================================

def search_modis_month(
    year: int,
    month: int
):
    """
    Search NASA Earthdata for one monthly MOD13C2
    Collection 6.1 granule.
    """

    start_date = pd.Timestamp(
        year=year,
        month=month,
        day=1
    )

    end_date = (
        start_date
        + pd.offsets.MonthEnd(1)
    )

    temporal = (
        start_date.strftime(
            "%Y-%m-%d"
        ),
        end_date.strftime(
            "%Y-%m-%d"
        )
    )

    try:

        results = earthaccess.search_data(
            short_name=PRODUCT_SHORT_NAME,
            version=VERSION,
            temporal=temporal
        )

    except Exception as error:

        print(
            f"   ⚠ Earthdata search failed "
            f"for {year}-{month:02d}"
        )

        print(
            f"     {error}"
        )

        return []

    return results


# ==========================================================
# DOWNLOAD MODIS MONTH
# ==========================================================

def download_modis_month(
    year: int,
    month: int
) -> Path | None:
    """
    Search and download one monthly MOD13C2 granule.

    Existing local files are reused automatically
    where possible.
    """

    results = search_modis_month(
        year=year,
        month=month
    )

    if not results:

        print(
            f"   ⚠ Not available: "
            f"{PRODUCT_SHORT_NAME} "
            f"{year}-{month:02d}"
        )

        return None

    # ------------------------------------------------------
    # MOD13C2 is global monthly data.
    # Select the first matching granule.
    # ------------------------------------------------------

    granule = results[0]

    try:

        # Suppress earthaccess internal FutureWarnings.
        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                FutureWarning
            )

            downloaded = earthaccess.download(
                [granule],
                local_path=str(RAW_DIR)
            )

    except Exception as error:

        print(
            f"   ⚠ Download failed: "
            f"{year}-{month:02d}"
        )

        print(
            f"     {error}"
        )

        return None

    if not downloaded:

        print(
            f"   ⚠ No file downloaded: "
            f"{year}-{month:02d}"
        )

        return None

    local_file = Path(
        downloaded[0]
    )

    if not local_file.exists():

        print(
            "   ⚠ Downloaded path does not exist:"
        )

        print(
            f"     {local_file}"
        )

        return None

    print(
        f"   ↓ Ready: {local_file.name}"
    )

    return local_file


# ==========================================================
# FIND NDVI DATASET
# ==========================================================

def find_ndvi_dataset(
    hdf: SD
) -> str:
    """
    Identify the NDVI Scientific Data Set inside
    the MOD13C2 HDF4 file.

    Returns
    -------
    str
        HDF dataset name.
    """

    datasets = hdf.datasets()

    if not datasets:

        raise RuntimeError(
            "No datasets found inside MOD13C2 HDF file."
        )

    # ------------------------------------------------------
    # First look for the expected MOD13 NDVI layer.
    # ------------------------------------------------------

    candidates = []

    for dataset_name in datasets.keys():

        name_upper = (
            dataset_name.upper()
        )

        if "NDVI" in name_upper:

            candidates.append(
                dataset_name
            )

    if not candidates:

        print(
            "\nAvailable HDF datasets:"
        )

        for dataset_name in datasets.keys():

            print(
                f"   - {dataset_name}"
            )

        raise RuntimeError(
            "\nCould not find NDVI dataset "
            "inside MOD13C2 HDF file."
        )

    # ------------------------------------------------------
    # Prefer dataset explicitly containing CMG.
    # ------------------------------------------------------

    for dataset_name in candidates:

        if "CMG" in dataset_name.upper():

            return dataset_name

    return candidates[0]


# ==========================================================
# READ MODIS NDVI
# ==========================================================

def read_modis_ndvi(
    modis_file: Path
):
    """
    Read MOD13C2 NDVI using pyhdf.

    Returns
    -------
    tuple
        ndvi_array
        valid_mask
        metadata
    """

    try:

        hdf = SD(
            str(modis_file),
            SDC.READ
        )

    except Exception as error:

        raise RuntimeError(
            "\nCould not open MODIS HDF4 file "
            "with pyhdf:\n"
            f"{modis_file}\n"
            f"{error}"
        )

    try:

        dataset_name = (
            find_ndvi_dataset(
                hdf
            )
        )

        print(
            f"   NDVI dataset: {dataset_name}"
        )

        sds = hdf.select(
            dataset_name
        )

        raw = (
            sds[:]
            .astype(np.float32)
        )

        attributes = (
            sds.attributes()
        )

        # --------------------------------------------------
        # Read metadata
        # --------------------------------------------------

        scale_factor = attributes.get(
            "scale_factor",
            DEFAULT_NDVI_SCALE_FACTOR
        )

        fill_value = attributes.get(
            "_FillValue",
            DEFAULT_FILL_VALUE
        )

        valid_range = attributes.get(
            "valid_range",
            None
        )

        try:

            scale_factor = float(
                scale_factor
            )

        except Exception:

            scale_factor = (
                DEFAULT_NDVI_SCALE_FACTOR
            )

        try:

            fill_value = float(
                fill_value
            )

        except Exception:

            fill_value = (
                DEFAULT_FILL_VALUE
            )

        print(
            f"   Raw raster shape: {raw.shape}"
        )

        print(
            f"   HDF scale metadata: {scale_factor}"
        )

        print(
            f"   Fill value: {fill_value}"
        )

        if valid_range is not None:

            print(
                f"   Metadata valid range: "
                f"{valid_range}"
            )

        # --------------------------------------------------
        # Validate dimensions
        # --------------------------------------------------

        if raw.ndim != 2:

            raise RuntimeError(
                f"Expected a 2-D NDVI array, "
                f"but received shape {raw.shape}."
            )

        height, width = (
            raw.shape
        )

        # --------------------------------------------------
        # Construct valid pixel mask BEFORE scaling
        # --------------------------------------------------

        valid_mask = np.isfinite(
            raw
        )

        valid_mask &= (
            raw != fill_value
        )

        # --------------------------------------------------
        # Prefer metadata valid range if sensible.
        # Otherwise use known MOD13 NDVI stored range.
        # --------------------------------------------------

        if (
            valid_range is not None
            and len(valid_range) >= 2
        ):

            stored_min = float(
                valid_range[0]
            )

            stored_max = float(
                valid_range[1]
            )

        else:

            stored_min = (
                VALID_STORED_MIN
            )

            stored_max = (
                VALID_STORED_MAX
            )

        valid_mask &= (
            raw >= stored_min
        )

        valid_mask &= (
            raw <= stored_max
        )

                # --------------------------------------------------
        # Apply MOD13C2 NDVI scaling
        # --------------------------------------------------
        #
        # MOD13C2 stores NDVI as scaled integers.
        #
        # Example:
        #
        #     stored value = 3500
        #     NDVI         = 3500 / 10000
        #                  = 0.3500
        #
        # In this HDF product, pyhdf exposes the metadata
        # scale factor as 10000.0. This is the divisor,
        # not a multiplier.
        #
        # --------------------------------------------------

        if scale_factor > 1:

            ndvi = (
                raw
                / scale_factor
            )

        else:

            ndvi = (
                raw
                * scale_factor
            )

        # --------------------------------------------------
        # Physical NDVI validation
        # --------------------------------------------------

        valid_mask &= (
            ndvi >= NDVI_MIN
        )

        valid_mask &= (
            ndvi <= NDVI_MAX
        )

        # --------------------------------------------------
        # Replace invalid pixels with NaN
        # --------------------------------------------------

        ndvi = np.where(
            valid_mask,
            ndvi,
            np.nan
        ).astype(
            np.float32
        )

        metadata = {
            "dataset_name": dataset_name,
            "scale_factor": scale_factor,
            "fill_value": fill_value,
            "height": height,
            "width": width
        }

        return (
            ndvi,
            valid_mask,
            metadata
        )

    finally:

        try:

            hdf.end()

        except Exception:

            pass


# ==========================================================
# BUILD GLOBAL MODIS TRANSFORM
# ==========================================================

def build_modis_transform(
    width: int,
    height: int
):
    """
    Build affine transform for the global MOD13C2
    latitude/longitude Climate Modeling Grid.

    The transform is derived from the actual raster
    dimensions rather than blindly assuming 7200 x 3600.
    """

    pixel_width = (
        360.0
        / width
    )

    pixel_height = (
        180.0
        / height
    )

    transform = from_origin(
        GLOBAL_LEFT,
        GLOBAL_TOP,
        pixel_width,
        pixel_height
    )

    return (
        transform,
        pixel_width,
        pixel_height
    )


# ==========================================================
# EXTRACT COUNTY NDVI
# ==========================================================

def extract_county_ndvi(
    modis_file: Path,
    boundaries: gpd.GeoDataFrame,
    date: pd.Timestamp
) -> pd.DataFrame:
    """
    Extract mean NDVI for every Kenya ADM1 polygon.

    The HDF4 raster is read using pyhdf and treated
    as a global geographic Climate Modeling Grid.
    """

    # ------------------------------------------------------
    # Read MODIS HDF
    # ------------------------------------------------------

    (
        ndvi,
        valid_mask,
        metadata
    ) = read_modis_ndvi(
        modis_file
    )

    height = (
        metadata["height"]
    )

    width = (
        metadata["width"]
    )

    # ------------------------------------------------------
    # Report grid
    # ------------------------------------------------------

    print(
        f"   MODIS grid: "
        f"{width} x {height}"
    )

    if (
        width != EXPECTED_WIDTH
        or height != EXPECTED_HEIGHT
    ):

        print(
            "   ⚠ Grid dimensions differ from the "
            "nominal 7200 x 3600 MOD13C2 grid."
        )

        print(
            "     Transform will be calculated from "
            "the actual dimensions."
        )

    # ------------------------------------------------------
    # Build global affine transform
    # ------------------------------------------------------

    (
        transform,
        pixel_width,
        pixel_height
    ) = build_modis_transform(
        width=width,
        height=height
    )

    print(
        f"   Pixel size: "
        f"{pixel_width:.6f}° x "
        f"{pixel_height:.6f}°"
    )

    records = []

    # ------------------------------------------------------
    # Process each county
    # ------------------------------------------------------

    for _, row in boundaries.iterrows():

        adm1_name = (
            row["adm1_name"]
        )

        geometry = (
            row.geometry
        )

        # --------------------------------------------------
        # Build mask:
        #
        # True  = inside county
        # False = outside county
        # --------------------------------------------------

        county_mask = geometry_mask(
            [geometry.__geo_interface__],
            out_shape=(
                height,
                width
            ),
            transform=transform,
            invert=True,
            all_touched=False
        )

        # --------------------------------------------------
        # Combine spatial and NDVI validity masks
        # --------------------------------------------------

        combined_mask = (
            county_mask
            & valid_mask
        )

        values = (
            ndvi[
                combined_mask
            ]
        )

        values = values[
            np.isfinite(values)
        ]

        # --------------------------------------------------
        # Calculate county mean
        # --------------------------------------------------

        if len(values) == 0:

            county_ndvi = (
                np.nan
            )

        else:

            county_ndvi = float(
                np.mean(values)
            )

        # --------------------------------------------------
        # Standardized AgriIntel record
        # --------------------------------------------------

        records.append(
            {
                "country": COUNTRY,
                "iso3": ISO3,
                "adm1_name": adm1_name,
                "date": date,
                "indicator": INDICATOR,
                "value": county_ndvi,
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
    Basic validation for one month.
    """

    if df.empty:

        print(
            f"   ⚠ {date:%Y-%m}: "
            f"No records produced"
        )

        return

    actual_units = (
        df["adm1_name"]
        .nunique()
    )

    missing_values = (
        df["value"]
        .isna()
        .sum()
    )

    if actual_units != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ {date:%Y-%m}: "
            f"{actual_units} ADM1 units "
            f"(expected {EXPECTED_ADM1_UNITS})"
        )

    if missing_values > 0:

        print(
            f"   ⚠ {date:%Y-%m}: "
            f"{missing_values} missing NDVI values"
        )

    valid = (
        df["value"]
        .dropna()
    )

    if not valid.empty:

        print(
            f"   NDVI range: "
            f"{valid.min():.4f} "
            f"to {valid.max():.4f}"
        )

        print(
            f"   Mean NDVI: "
            f"{valid.mean():.4f}"
        )

        # --------------------------------------------------
        # Sanity checks
        # --------------------------------------------------

        if (
            valid.min() < NDVI_MIN
            or valid.max() > NDVI_MAX
        ):

            raise ValueError(
                f"\nInvalid physical NDVI values "
                f"detected for {date:%Y-%m}."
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
    Search, download, read, and process one month.
    """

    date = pd.Timestamp(
        year=year,
        month=month,
        day=1
    )

    print(
        f"\n🌱 Processing {date:%Y-%m}"
    )

    # ------------------------------------------------------
    # Download / locate MODIS file
    # ------------------------------------------------------

    modis_file = (
        download_modis_month(
            year=year,
            month=month
        )
    )

    if modis_file is None:

        return None

    # ------------------------------------------------------
    # Extract county NDVI
    # ------------------------------------------------------

    df = extract_county_ndvi(
        modis_file=modis_file,
        boundaries=boundaries,
        date=date
    )

    # ------------------------------------------------------
    # Validate month
    # ------------------------------------------------------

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
    Save standardized vegetation dataset as CSV.
    """

    output_file = (
        PROCESSED_DIR
        / "kenya_modis_ndvi_monthly_adm1.csv"
    )

    df = (
        df
        .sort_values(
            [
                "adm1_name",
                "date"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(
        "\n💾 Processed vegetation saved:"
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
    Save Excel copy for prototype inspection.
    """

    output_file = (
        PROCESSED_DIR
        / "kenya_modis_ndvi_monthly_adm1.xlsx"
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
    Print final vegetation validation summary.
    """

    print(
        "\n=========================================="
    )

    print(
        "VEGETATION DATASET VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Records: "
        f"{len(df):,}"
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
        f"Missing NDVI values: "
        f"{df['value'].isna().sum():,}"
    )

    valid = (
        df["value"]
        .dropna()
    )

    if not valid.empty:

        print(
            f"Minimum NDVI: "
            f"{valid.min():.4f}"
        )

        print(
            f"Maximum NDVI: "
            f"{valid.max():.4f}"
        )

        print(
            f"Mean NDVI: "
            f"{valid.mean():.4f}"
        )

    else:

        print(
            "⚠ No valid NDVI values found."
        )

    # ------------------------------------------------------
    # Duplicate check
    # ------------------------------------------------------

    duplicate_count = (
        df.duplicated(
            subset=[
                "iso3",
                "adm1_name",
                "date",
                "indicator"
            ]
        )
        .sum()
    )

    print(
        f"Duplicate records: "
        f"{duplicate_count:,}"
    )

    # ------------------------------------------------------
    # Month / expected record validation
    # ------------------------------------------------------

    number_months = (
        df["date"]
        .nunique()
    )

    expected_records = (
        number_months
        * EXPECTED_ADM1_UNITS
    )

    print(
        f"Months available: "
        f"{number_months}"
    )

    print(
        f"Expected county-month records: "
        f"{expected_records:,}"
    )

    # ------------------------------------------------------
    # County list
    # ------------------------------------------------------

    print(
        "\nCounties:"
    )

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

    print(
        "==========================================\n"
    )


# ==========================================================
# MAIN VEGETATION INGESTION PIPELINE
# ==========================================================

def ingest_vegetation(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR
) -> pd.DataFrame:
    """
    Complete MODIS NDVI ingestion pipeline.

    Workflow
    --------
    1. Authenticate with NASA Earthdata
    2. Load Kenya ADM1 boundaries
    3. Search MOD13C2 monthly granules
    4. Download HDF4 files
    5. Read NDVI using pyhdf
    6. Aggregate NDVI to ADM1
    7. Standardize output
    8. Validate
    9. Save CSV and Excel
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL VEGETATION INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: {COUNTRY}"
    )

    print(
        f"Source:  {SOURCE}"
    )

    print(
        f"Product: {PRODUCT_SHORT_NAME}.{VERSION}"
    )

    print(
        f"Period:  {start_year} - {end_year}"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # 1. Authenticate
    # ------------------------------------------------------

    authenticate_earthdata()

    # ------------------------------------------------------
    # 2. Load boundaries
    # ------------------------------------------------------

    boundaries = (
        load_boundaries()
    )

    results = []

    current_date = (
        pd.Timestamp.today()
    )

    # ------------------------------------------------------
    # 3. Process months
    # ------------------------------------------------------

    for year in range(
        start_year,
        end_year + 1
    ):

        for month in range(
            1,
            13
        ):

            date = pd.Timestamp(
                year=year,
                month=month,
                day=1
            )

            # ----------------------------------------------
            # Do not attempt future months
            # ----------------------------------------------

            if date > current_date:

                continue

            df_month = (
                process_month(
                    year=year,
                    month=month,
                    boundaries=boundaries
                )
            )

            if (
                df_month is not None
                and not df_month.empty
            ):

                results.append(
                    df_month
                )

    # ------------------------------------------------------
    # Ensure data were processed
    # ------------------------------------------------------

    if not results:

        raise RuntimeError(
            "\nNo MODIS NDVI data were processed.\n"
            "Check Earthdata authentication, "
            "MOD13C2 availability, and HDF reading."
        )

    # ------------------------------------------------------
    # Combine monthly data
    # ------------------------------------------------------

    vegetation = pd.concat(
        results,
        ignore_index=True
    )

    # ------------------------------------------------------
    # Remove duplicates
    # ------------------------------------------------------

    vegetation = (
        vegetation
        .drop_duplicates(
            subset=[
                "iso3",
                "adm1_name",
                "date",
                "indicator"
            ]
        )
        .copy()
    )

    # ------------------------------------------------------
    # Ensure datetime
    # ------------------------------------------------------

    vegetation["date"] = (
        pd.to_datetime(
            vegetation["date"]
        )
    )

    # ------------------------------------------------------
    # Sort
    # ------------------------------------------------------

    vegetation = (
        vegetation
        .sort_values(
            [
                "adm1_name",
                "date"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ------------------------------------------------------
    # Final validation
    # ------------------------------------------------------

    validate_final_dataset(
        vegetation
    )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    save_processed_data(
        vegetation
    )

    save_excel_copy(
        vegetation
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ VEGETATION INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return vegetation


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # FIRST TEST
    # ------------------------------------------------------
    #
    # Keep 2025 only until we verify:
    #
    #   ✓ HDF4 opens with pyhdf
    #   ✓ NDVI dataset is identified
    #   ✓ grid is 7200 x 3600
    #   ✓ scale factor is 0.0001
    #   ✓ 47 counties are produced
    #   ✓ county NDVI values are sensible
    #
    # Then change start_year to 2000.
    #
    # ------------------------------------------------------

    vegetation = ingest_vegetation(
        start_year=2000,
        end_year=2026
    )

    print(
        vegetation.tail(20)
    )