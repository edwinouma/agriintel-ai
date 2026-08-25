# ==========================================================
# AGRIINTEL AI
# GLDAS MONTHLY SOIL MOISTURE INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Search, download, extract, and aggregate monthly
#   soil moisture to AgriIntel administrative units.
#
# Prototype:
#   Kenya - ADM1 counties
#
# Source:
#   NASA GLDAS Noah Land Surface Model
#
# Product:
#   GLDAS_NOAH025_M
#   Version 2.1
#
# Resolution:
#   0.25 degree
#
# Temporal resolution:
#   Monthly
#
# Variable:
#   SoilMoi0_10cm_inst
#
# Meaning:
#   Average soil moisture in upper 0-10 cm soil layer
#
# Unit:
#   kg/m²
#
# Historical coverage:
#   2000 -> present
#
# Outputs:
#   data/raw/soil_moisture/
#   data/processed/soil_moisture/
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
import xarray as xr


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "soil_moisture"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "soil_moisture"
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

SOURCE = "NASA GLDAS Noah v2.1"

PRODUCT_SHORT_NAME = "GLDAS_NOAH025_M"

VERSION = "2.1"

VARIABLE = "SoilMoi0_10cm_inst"

INDICATOR = "soil_moisture_0_10cm"

UNIT = "kg/m²"

EXPECTED_ADM1_UNITS = 47


# ==========================================================
# KENYA SPATIAL BOUNDING BOX
# ==========================================================
#
# Used in Earthdata search to ensure that returned
# granules overlap Kenya.
#
# Order:
#   west, south, east, north
#
# ==========================================================

KENYA_BBOX = (
    33.5,
    -5.0,
    42.5,
    5.5
)


# ==========================================================
# EARTHDATA AUTHENTICATION
# ==========================================================

def authenticate_earthdata():
    """
    Authenticate with NASA Earthdata.

    First tries persisted credentials and falls back
    to interactive authentication.
    """

    print(
        "\n🔐 Authenticating with NASA Earthdata..."
    )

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

def load_boundaries():
    """
    Load Kenya ADM1 boundaries and ensure WGS84.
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

    gdf = gdf[
        gdf.geometry.notna()
    ].copy()

    gdf = gdf[
        ~gdf.geometry.is_empty
    ].copy()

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
# SEARCH GLDAS MONTH
# ==========================================================

def search_gldas_month(
    year,
    month
):
    """
    Search NASA Earthdata for one monthly GLDAS Noah
    0.25-degree Version 2.1 granule.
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

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                FutureWarning
            )

            results = earthaccess.search_data(
                short_name=PRODUCT_SHORT_NAME,
                version=VERSION,
                temporal=temporal,
                bounding_box=KENYA_BBOX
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
# DOWNLOAD GLDAS MONTH
# ==========================================================

def download_gldas_month(
    year,
    month
):
    """
    Search and download one monthly GLDAS file.

    Existing local downloads can be reused by
    earthaccess.
    """

    results = search_gldas_month(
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

    # GLDAS monthly is global.
    granule = results[0]

    try:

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
# IDENTIFY COORDINATE NAMES
# ==========================================================

def identify_coordinates(
    dataset
):
    """
    Identify latitude and longitude coordinate names.
    """

    lat_candidates = [
        "lat",
        "latitude",
        "Y"
    ]

    lon_candidates = [
        "lon",
        "longitude",
        "X"
    ]

    lat_name = None
    lon_name = None

    for candidate in lat_candidates:

        if candidate in dataset.coords:

            lat_name = candidate
            break

    for candidate in lon_candidates:

        if candidate in dataset.coords:

            lon_name = candidate
            break

    if lat_name is None:

        raise RuntimeError(
            "\nCould not identify latitude coordinate "
            "in GLDAS NetCDF file."
        )

    if lon_name is None:

        raise RuntimeError(
            "\nCould not identify longitude coordinate "
            "in GLDAS NetCDF file."
        )

    return (
        lat_name,
        lon_name
    )


# ==========================================================
# OPEN GLDAS FILE
# ==========================================================

def open_gldas_file(
    file_path
):
    """
    Open GLDAS NetCDF4 file using xarray.
    """

    try:

        dataset = xr.open_dataset(
            file_path,
            engine="netcdf4"
        )

    except Exception as error:

        raise RuntimeError(
            "\nCould not open GLDAS NetCDF file:\n"
            f"{file_path}\n\n"
            f"{error}"
        )

    return dataset


# ==========================================================
# READ SOIL MOISTURE
# ==========================================================

def read_soil_moisture(
    file_path
):
    """
    Read GLDAS upper-layer soil moisture.

    Returns
    -------
    DataArray
    """

    dataset = open_gldas_file(
        file_path
    )

    if VARIABLE not in dataset.data_vars:

        print(
            "\nAvailable GLDAS variables:"
        )

        for variable in dataset.data_vars:

            print(
                f"   - {variable}"
            )

        dataset.close()

        raise RuntimeError(
            f"\nVariable '{VARIABLE}' "
            f"was not found in GLDAS file."
        )

    lat_name, lon_name = (
        identify_coordinates(
            dataset
        )
    )

    soil_moisture = (
        dataset[
            VARIABLE
        ]
    )

    # ------------------------------------------------------
    # Remove time dimension if there is exactly one
    # monthly observation in the file.
    # ------------------------------------------------------

    if "time" in soil_moisture.dims:

        if soil_moisture.sizes[
            "time"
        ] == 1:

            soil_moisture = (
                soil_moisture
                .isel(
                    time=0
                )
            )

        else:

            soil_moisture = (
                soil_moisture
                .mean(
                    dim="time",
                    skipna=True
                )
            )

    # ------------------------------------------------------
    # Load into memory before closing NetCDF file.
    # ------------------------------------------------------

    soil_moisture = (
        soil_moisture
        .load()
    )

    dataset.close()

    print(
        f"   Variable: {VARIABLE}"
    )

    print(
        f"   Grid shape: "
        f"{soil_moisture.shape}"
    )

    print(
        f"   Latitude coordinate: "
        f"{lat_name}"
    )

    print(
        f"   Longitude coordinate: "
        f"{lon_name}"
    )

    return (
        soil_moisture,
        lat_name,
        lon_name
    )


# ==========================================================
# CREATE GRID POINT GEODATAFRAME
# ==========================================================

def create_grid_points(
    soil_moisture,
    lat_name,
    lon_name
):
    """
    Convert GLDAS grid cells to geographic point
    observations located at cell centres.

    This is appropriate for our 0.25-degree prototype
    county aggregation and avoids complicated raster
    conversion.
    """

    latitudes = (
        soil_moisture[
            lat_name
        ]
        .values
    )

    longitudes = (
        soil_moisture[
            lon_name
        ]
        .values
    )

    values = (
        soil_moisture
        .values
    )

    # ------------------------------------------------------
    # Ensure array order corresponds to lat x lon.
    # ------------------------------------------------------

    soil_moisture = (
        soil_moisture
        .transpose(
            lat_name,
            lon_name
        )
    )

    values = (
        soil_moisture
        .values
    )

    lon_grid, lat_grid = (
        np.meshgrid(
            longitudes,
            latitudes
        )
    )

    flat_lon = (
        lon_grid
        .ravel()
    )

    flat_lat = (
        lat_grid
        .ravel()
    )

    flat_values = (
        values
        .ravel()
    )

    # ------------------------------------------------------
    # Valid data only
    # ------------------------------------------------------

    valid = (
        np.isfinite(
            flat_values
        )
    )

    # GLDAS soil moisture should not be negative.

    valid &= (
        flat_values >= 0
    )

    df = pd.DataFrame(
        {
            "longitude": (
                flat_lon[
                    valid
                ]
            ),

            "latitude": (
                flat_lat[
                    valid
                ]
            ),

            "soil_moisture": (
                flat_values[
                    valid
                ]
            )
        }
    )

    # ------------------------------------------------------
    # Restrict to Kenya + small buffer before creating
    # geometries. This dramatically reduces spatial work.
    # ------------------------------------------------------

    west, south, east, north = (
        KENYA_BBOX
    )

    df = df[
        (
            df["longitude"] >= west
        )
        &
        (
            df["longitude"] <= east
        )
        &
        (
            df["latitude"] >= south
        )
        &
        (
            df["latitude"] <= north
        )
    ].copy()

    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(
            df["longitude"],
            df["latitude"]
        ),
        crs="EPSG:4326"
    )

    return points


# ==========================================================
# AGGREGATE TO COUNTIES
# ==========================================================

def aggregate_to_counties(
    grid_points,
    boundaries,
    date
):
    """
    Aggregate GLDAS soil moisture to Kenya ADM1 counties.

    Standard method:
        Mean of GLDAS grid-cell centres falling within
        each county.

    Fallback:
        If no GLDAS cell centre falls within a county,
        use the nearest valid GLDAS grid cell.

    The aggregation method is retained in the output
    for transparency.
    """

    # ------------------------------------------------------
    # Standard spatial join
    # ------------------------------------------------------

    joined = gpd.sjoin(
        grid_points,
        boundaries[
            [
                "adm1_name",
                "geometry"
            ]
        ],
        how="inner",
        predicate="within"
    )

    # ------------------------------------------------------
    # Standard county statistics
    # ------------------------------------------------------

    stats = (
        joined
        .groupby(
            "adm1_name"
        )[
            "soil_moisture"
        ]
        .agg(
            [
                "mean",
                "median",
                "std",
                "min",
                "max",
                "count"
            ]
        )
        .reset_index()
    )

    # ------------------------------------------------------
    # Identify counties without a GLDAS cell centre
    # ------------------------------------------------------

    all_counties = set(
        boundaries[
            "adm1_name"
        ]
        .unique()
    )

    represented_counties = set(
        stats[
            "adm1_name"
        ]
        .unique()
    )

    missing_counties = (
        all_counties
        - represented_counties
    )

    # ------------------------------------------------------
    # Standard records
    # ------------------------------------------------------

    records = []

    for _, row in stats.iterrows():

        records.append(
            {
                "country": COUNTRY,
                "iso3": ISO3,
                "adm1_name": row[
                    "adm1_name"
                ],
                "date": date,
                "indicator": INDICATOR,
                "value": row[
                    "mean"
                ],
                "median": row[
                    "median"
                ],
                "std": row[
                    "std"
                ],
                "min": row[
                    "min"
                ],
                "max": row[
                    "max"
                ],
                "pixel_count": int(
                    row["count"]
                ),
                "aggregation_method": (
                    "grid_cells_within_county"
                ),
                "unit": UNIT,
                "source": SOURCE
            }
        )

    # ------------------------------------------------------
    # Fallback for small counties
    # ------------------------------------------------------
    #
    # GLDAS has a coarse 0.25-degree grid.
    # Small counties such as Mombasa may contain no
    # GLDAS grid-cell centre.
    #
    # For such counties we use the nearest valid GLDAS
    # cell to the county geometry.
    #
    # Distance calculations are performed in a projected
    # CRS rather than geographic degrees.
    #
    # Kenya is covered reasonably by EPSG:3857 for this
    # simple nearest-cell fallback.
    # ------------------------------------------------------

    if missing_counties:

        print(
            "   ⚠ Counties without internal "
            "GLDAS cell centres:"
        )

        for county in sorted(
            missing_counties
        ):

            print(
                f"      - {county}"
            )

        projected_points = (
            grid_points
            .to_crs(
                "EPSG:3857"
            )
            .copy()
        )

        projected_boundaries = (
            boundaries
            .to_crs(
                "EPSG:3857"
            )
            .copy()
        )

        for county in sorted(
            missing_counties
        ):

            county_row = (
                projected_boundaries[
                    projected_boundaries[
                        "adm1_name"
                    ] == county
                ]
            )

            if county_row.empty:

                continue

            county_geometry = (
                county_row
                .iloc[0]
                .geometry
            )

            # --------------------------------------------------
            # Distance from every candidate GLDAS cell centre
            # to the county polygon.
            # --------------------------------------------------

            distances = (
                projected_points
                .geometry
                .distance(
                    county_geometry
                )
            )

            nearest_index = (
                distances
                .idxmin()
            )

            nearest_row = (
                grid_points
                .loc[
                    nearest_index
                ]
            )

            nearest_value = float(
                nearest_row[
                    "soil_moisture"
                ]
            )

            nearest_distance_km = (
                float(
                    distances.loc[
                        nearest_index
                    ]
                )
                / 1000.0
            )

            print(
                f"   ↳ {county}: "
                f"nearest GLDAS cell = "
                f"{nearest_value:.3f} {UNIT}, "
                f"distance = "
                f"{nearest_distance_km:.2f} km"
            )

            records.append(
                {
                    "country": COUNTRY,
                    "iso3": ISO3,
                    "adm1_name": county,
                    "date": date,
                    "indicator": INDICATOR,
                    "value": nearest_value,
                    "median": nearest_value,
                    "std": np.nan,
                    "min": nearest_value,
                    "max": nearest_value,
                    "pixel_count": 1,
                    "aggregation_method": (
                        "nearest_grid_cell"
                    ),
                    "unit": UNIT,
                    "source": SOURCE
                }
            )

    # ------------------------------------------------------
    # Final dataframe
    # ------------------------------------------------------

    output = pd.DataFrame(
        records
    )

    # Ensure all counties are represented.

    output = (
        output
        .sort_values(
            "adm1_name"
        )
        .reset_index(
            drop=True
        )
    )

    return output


# ==========================================================
# VALIDATE MONTH
# ==========================================================

def validate_month(
    df,
    date
):
    """
    Validate one monthly county dataset.
    """

    actual_units = (
        df["adm1_name"]
        .nunique()
    )

    missing = (
        df["value"]
        .isna()
        .sum()
    )

    print(
        f"   Counties: {actual_units}"
    )

    if missing > 0:

        print(
            f"   ⚠ Missing county values: "
            f"{missing}"
        )

    valid = (
        df["value"]
        .dropna()
    )

    if not valid.empty:

        print(
            f"   Soil moisture range: "
            f"{valid.min():.3f} "
            f"to "
            f"{valid.max():.3f} "
            f"{UNIT}"
        )

        print(
            f"   Mean soil moisture: "
            f"{valid.mean():.3f} "
            f"{UNIT}"
        )

    if actual_units != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected "
            f"{EXPECTED_ADM1_UNITS} counties"
        )


# ==========================================================
# PROCESS ONE MONTH
# ==========================================================

def process_month(
    year,
    month,
    boundaries
):
    """
    Download and process one GLDAS monthly granule.
    """

    date = pd.Timestamp(
        year=year,
        month=month,
        day=1
    )

    print(
        f"\n💧 Processing {date:%Y-%m}"
    )

    # ------------------------------------------------------
    # Download
    # ------------------------------------------------------

    file_path = (
        download_gldas_month(
            year=year,
            month=month
        )
    )

    if file_path is None:

        return None

    # ------------------------------------------------------
    # Read
    # ------------------------------------------------------

    (
        soil_moisture,
        lat_name,
        lon_name
    ) = read_soil_moisture(
        file_path
    )

    # ------------------------------------------------------
    # Convert grid to points
    # ------------------------------------------------------

    grid_points = (
        create_grid_points(
            soil_moisture=soil_moisture,
            lat_name=lat_name,
            lon_name=lon_name
        )
    )

    print(
        f"   Kenya-area GLDAS cells: "
        f"{len(grid_points)}"
    )

    # ------------------------------------------------------
    # County aggregation
    # ------------------------------------------------------

    df = (
        aggregate_to_counties(
            grid_points=grid_points,
            boundaries=boundaries,
            date=date
        )
    )

    # ------------------------------------------------------
    # Validation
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
# VALIDATE FINAL DATASET
# ==========================================================

def validate_final_dataset(
    df
):
    """
    Validate complete soil-moisture time series.
    """

    print(
        "\n=========================================="
    )

    print(
        "SOIL MOISTURE DATASET VALIDATION"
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
        f"Months: "
        f"{df['date'].nunique()}"
    )

    print(
        f"Missing values: "
        f"{df['value'].isna().sum():,}"
    )

    duplicates = (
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
        f"{duplicates:,}"
    )

    valid = (
        df["value"]
        .dropna()
    )

    if not valid.empty:

        print(
            f"Minimum soil moisture: "
            f"{valid.min():.3f} {UNIT}"
        )

        print(
            f"Maximum soil moisture: "
            f"{valid.max():.3f} {UNIT}"
        )

        print(
            f"Mean soil moisture: "
            f"{valid.mean():.3f} {UNIT}"
        )

    # ------------------------------------------------------
    # Coverage check
    # ------------------------------------------------------

    months = (
        df["date"]
        .nunique()
    )

    expected_records = (
        months
        * EXPECTED_ADM1_UNITS
    )

    print(
        f"Expected county-month records: "
        f"{expected_records:,}"
    )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE DATA
# ==========================================================

def save_processed_data(
    df
):
    """
    Save complete soil-moisture time series.
    """

    csv_file = (
        PROCESSED_DIR
        / "kenya_soil_moisture_monthly_adm1.csv"
    )

    excel_file = (
        PROCESSED_DIR
        / "kenya_soil_moisture_monthly_adm1.xlsx"
    )

    df.to_csv(
        csv_file,
        index=False
    )

    df.to_excel(
        excel_file,
        index=False
    )

    print(
        "\n💾 Processed soil moisture saved:"
    )

    print(
        f"   {csv_file}"
    )

    print(
        f"   {excel_file}"
    )

    return (
        csv_file,
        excel_file
    )


# ==========================================================
# MAIN INGESTION PIPELINE
# ==========================================================

def ingest_soil_moisture(
    start_year=START_YEAR,
    end_year=END_YEAR
):
    """
    Complete AgriIntel GLDAS soil-moisture pipeline.

    Workflow
    --------
    1. Authenticate with Earthdata
    2. Load Kenya ADM1 boundaries
    3. Search monthly GLDAS granules
    4. Download NetCDF4 files
    5. Extract 0-10 cm soil moisture
    6. Spatially aggregate to counties
    7. Validate
    8. Save CSV + Excel
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL SOIL MOISTURE INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country:   {COUNTRY}"
    )

    print(
        f"Source:    {SOURCE}"
    )

    print(
        f"Product:   {PRODUCT_SHORT_NAME}"
    )

    print(
        f"Variable:  {VARIABLE}"
    )

    print(
        f"Period:    {start_year} - {end_year}"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # Authenticate
    # ------------------------------------------------------

    authenticate_earthdata()

    # ------------------------------------------------------
    # Boundaries
    # ------------------------------------------------------

    boundaries = (
        load_boundaries()
    )

    results = []

    current_date = (
        pd.Timestamp.today()
    )

    # ------------------------------------------------------
    # Monthly processing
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
    # Ensure data exist
    # ------------------------------------------------------

    if not results:

        raise RuntimeError(
            "\nNo GLDAS soil-moisture data "
            "were processed."
        )

    # ------------------------------------------------------
    # Combine
    # ------------------------------------------------------

    soil_moisture = pd.concat(
        results,
        ignore_index=True
    )

    # ------------------------------------------------------
    # Clean
    # ------------------------------------------------------

    soil_moisture[
        "date"
    ] = pd.to_datetime(
        soil_moisture[
            "date"
        ]
    )

    soil_moisture = (
        soil_moisture
        .drop_duplicates(
            subset=[
                "iso3",
                "adm1_name",
                "date",
                "indicator"
            ]
        )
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
        soil_moisture
    )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    save_processed_data(
        soil_moisture
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ SOIL MOISTURE INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return soil_moisture


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    soil_moisture = ingest_soil_moisture(
        start_year=2000,
        end_year=2026
    )

    print(
        soil_moisture.tail(20)
    )