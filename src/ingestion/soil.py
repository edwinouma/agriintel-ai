# ==========================================================
# AGRIINTEL AI
# SOILGRIDS SPATIAL SOIL INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Download spatial SoilGrids raster layers and aggregate
#   soil properties to Kenya ADM1 counties.
#
# Prototype:
#   Kenya - ADM1 counties
#
# Source:
#   ISRIC SoilGrids
#
# Resolution:
#   5 km aggregated SoilGrids layers
#
# Properties:
#   - Soil organic carbon (SOC)
#   - Soil pH
#   - Clay content
#   - Sand content
#
# Depth:
#   Weighted 0-15 cm topsoil estimate:
#
#       0-5 cm   -> weight 5
#       5-15 cm  -> weight 10
#
# Method:
#   1. Download global SoilGrids GeoTIFFs
#   2. Read raster spatially
#   3. Reproject Kenya ADM1 polygons to raster CRS
#   4. Extract all valid pixels inside each county
#   5. Calculate county statistics
#   6. Combine depth layers
#   7. Save standardized AgriIntel soil dataset
#
# Outputs:
#
#   data/raw/soil/
#   data/processed/soil/
#
# ==========================================================


from pathlib import Path
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
import requests


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "soil"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "soil"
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
# GENERAL CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"

ISO3 = "KEN"

SOURCE = "ISRIC SoilGrids"

RESOLUTION = "5000m"

EXPECTED_ADM1_UNITS = 47


# ==========================================================
# SOILGRIDS DOWNLOAD LOCATION
# ==========================================================

SOILGRIDS_BASE_URL = (
    "https://files.isric.org/"
    "soilgrids/latest/data_aggregated/5000m"
)


# ==========================================================
# SOIL PROPERTIES
# ==========================================================
#
# SoilGrids stored values require conversion.
#
# SOC:
#     stored in dg/kg
#     divide by 10 -> g/kg
#
# pH:
#     stored in pH x 10
#     divide by 10 -> pH
#
# clay/sand:
#     stored in g/kg
#     divide by 10 -> %
#
# ==========================================================

SOIL_PROPERTIES = {

    "soil_organic_carbon": {

        "code": "soc",

        "unit": "g/kg",

        "divisor": 10.0
    },

    "soil_ph": {

        "code": "phh2o",

        "unit": "pH",

        "divisor": 10.0
    },

    "soil_clay": {

        "code": "clay",

        "unit": "%",

        "divisor": 10.0
    },

    "soil_sand": {

        "code": "sand",

        "unit": "%",

        "divisor": 10.0
    }
}


# ==========================================================
# DEPTH CONFIGURATION
# ==========================================================

DEPTHS = {

    "0-5cm": 5,

    "5-15cm": 10
}


# ==========================================================
# HTTP SESSION
# ==========================================================

SESSION = requests.Session()

SESSION.headers.update(
    {
        "User-Agent": (
            "AgriIntel-AI/1.0 "
            "Agricultural-Investment-Intelligence"
        )
    }
)


# ==========================================================
# LOAD ADMINISTRATIVE BOUNDARIES
# ==========================================================

def load_boundaries():
    """
    Load Kenya ADM1 administrative boundaries.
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
            "in Kenya ADM1 boundaries."
        )

    gdf = gdf[
        gdf.geometry.notna()
    ].copy()

    gdf = gdf[
        ~gdf.geometry.is_empty
    ].copy()

    if gdf.crs is None:

        raise ValueError(
            "Kenya ADM1 boundary dataset has no CRS."
        )

    print(
        f"   ✓ Loaded {len(gdf)} administrative units"
    )

    if len(gdf) != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected {EXPECTED_ADM1_UNITS} "
            f"ADM1 units"
        )

    return gdf


# ==========================================================
# BUILD SOILGRIDS FILENAME
# ==========================================================

def build_filename(
    property_code,
    depth
):
    """
    Construct SoilGrids aggregated raster filename.

    Example:
        soc_0-5cm_mean_5000.tif
    """

    return (
        f"{property_code}_"
        f"{depth}_"
        f"mean_5000.tif"
    )


# ==========================================================
# BUILD SOILGRIDS URL
# ==========================================================

def build_download_url(
    property_code,
    depth
):
    """
    Construct SoilGrids download URL.
    """

    filename = build_filename(
        property_code,
        depth
    )

    return (
        f"{SOILGRIDS_BASE_URL}/"
        f"{property_code}/"
        f"{filename}"
    )


# ==========================================================
# DOWNLOAD FILE
# ==========================================================

def download_file(
    property_code,
    depth
):
    """
    Download one SoilGrids raster.

    Existing local files are reused.
    """

    filename = build_filename(
        property_code,
        depth
    )

    output_file = (
        RAW_DIR
        / filename
    )

    # ------------------------------------------------------
    # Reuse existing valid download
    # ------------------------------------------------------

    if (
        output_file.exists()
        and output_file.stat().st_size > 1000
    ):

        print(
            f"   ✓ Existing: {filename}"
        )

        return output_file

    url = build_download_url(
        property_code,
        depth
    )

    print(
        f"   ↓ Downloading: {filename}"
    )

    try:

        with SESSION.get(
            url,
            stream=True,
            timeout=180
        ) as response:

            response.raise_for_status()

            total_size = int(
                response.headers.get(
                    "content-length",
                    0
                )
            )

            downloaded = 0

            with open(
                output_file,
                "wb"
            ) as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if not chunk:

                        continue

                    file.write(
                        chunk
                    )

                    downloaded += len(
                        chunk
                    )

                    if total_size > 0:

                        progress = (
                            downloaded
                            / total_size
                            * 100
                        )

                        print(
                            f"\r      {progress:5.1f}%",
                            end=""
                        )

        print()

    except requests.RequestException as error:

        if output_file.exists():

            output_file.unlink()

        raise RuntimeError(
            f"\nCould not download:\n"
            f"{url}\n\n"
            f"{error}"
        )

    # ------------------------------------------------------
    # Basic file validation
    # ------------------------------------------------------

    if (
        not output_file.exists()
        or output_file.stat().st_size < 1000
    ):

        raise RuntimeError(
            f"Downloaded raster appears invalid:\n"
            f"{output_file}"
        )

    print(
        f"   ✓ Downloaded: {filename}"
    )

    return output_file


# ==========================================================
# DOWNLOAD ALL SOIL LAYERS
# ==========================================================

def download_soil_layers():
    """
    Download all required SoilGrids layers.

    4 properties x 2 depths = 8 rasters.
    """

    print(
        "\n🌱 Preparing SoilGrids raster layers..."
    )

    raster_files = {}

    for (
        indicator,
        config
    ) in SOIL_PROPERTIES.items():

        property_code = (
            config["code"]
        )

        raster_files[
            indicator
        ] = {}

        print(
            f"\n   Property: {indicator}"
        )

        for depth in DEPTHS:

            raster_file = (
                download_file(
                    property_code=property_code,
                    depth=depth
                )
            )

            raster_files[
                indicator
            ][
                depth
            ] = raster_file

            # Small pause only between large file requests.
            time.sleep(
                0.5
            )

    return raster_files


# ==========================================================
# READ COUNTY RASTER VALUES
# ==========================================================

def extract_county_values(
    raster_file,
    boundaries
):
    """
    Extract raster pixels for every Kenya ADM1 county.

    Returns
    -------
    DataFrame

    Columns:
        adm1_name
        mean
        median
        std
        min
        max
        pixel_count
    """

    records = []

    with rasterio.open(
        raster_file
    ) as src:

        print(
            f"      Raster CRS: {src.crs}"
        )

        print(
            f"      Raster size: "
            f"{src.width} x {src.height}"
        )

        print(
            f"      NoData: {src.nodata}"
        )

        # --------------------------------------------------
        # Reproject boundaries to raster CRS
        # --------------------------------------------------

        county_gdf = boundaries.to_crs(
            src.crs
        )

        for _, row in county_gdf.iterrows():

            adm1_name = (
                row["adm1_name"]
            )

            geometry = (
                row.geometry
            )

            try:

                clipped, _ = mask(
                    src,
                    [
                        geometry.__geo_interface__
                    ],
                    crop=True,
                    filled=False,
                    all_touched=False
                )

            except ValueError:

                print(
                    f"      ⚠ No raster overlap: "
                    f"{adm1_name}"
                )

                records.append(
                    {
                        "adm1_name": adm1_name,
                        "mean": np.nan,
                        "median": np.nan,
                        "std": np.nan,
                        "min": np.nan,
                        "max": np.nan,
                        "pixel_count": 0
                    }
                )

                continue

            # --------------------------------------------------
            # First band
            # --------------------------------------------------

            data = clipped[0]

            # --------------------------------------------------
            # MaskedArray -> valid values
            # --------------------------------------------------

            if np.ma.isMaskedArray(
                data
            ):

                values = (
                    data
                    .compressed()
                )

            else:

                values = (
                    data
                    .ravel()
                )

            values = np.asarray(
                values,
                dtype=np.float64
            )

            # --------------------------------------------------
            # Remove invalid values
            # --------------------------------------------------

            values = values[
                np.isfinite(
                    values
                )
            ]

            if src.nodata is not None:

                values = values[
                    values != src.nodata
                ]

            # SoilGrids physical properties should not
            # contain negative stored values.

            values = values[
                values >= 0
            ]

            # --------------------------------------------------
            # Calculate statistics
            # --------------------------------------------------

            if len(values) == 0:

                record = {
                    "adm1_name": adm1_name,
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "pixel_count": 0
                }

            else:

                record = {
                    "adm1_name": adm1_name,

                    "mean": float(
                        np.mean(values)
                    ),

                    "median": float(
                        np.median(values)
                    ),

                    "std": float(
                        np.std(values)
                    ),

                    "min": float(
                        np.min(values)
                    ),

                    "max": float(
                        np.max(values)
                    ),

                    "pixel_count": int(
                        len(values)
                    )
                }

            records.append(
                record
            )

    return pd.DataFrame(
        records
    )


# ==========================================================
# PROCESS PROPERTY
# ==========================================================

def process_property(
    indicator,
    config,
    raster_files,
    boundaries
):
    """
    Process both soil depth layers for one property
    and calculate weighted 0-15 cm county statistics.
    """

    print(
        f"\n🌱 Processing {indicator}"
    )

    depth_results = {}

    # ------------------------------------------------------
    # Extract each depth
    # ------------------------------------------------------

    for depth in DEPTHS:

        print(
            f"   → Depth {depth}"
        )

        raster_file = (
            raster_files[
                indicator
            ][
                depth
            ]
        )

        depth_df = (
            extract_county_values(
                raster_file=raster_file,
                boundaries=boundaries
            )
        )

        depth_results[
            depth
        ] = depth_df

    # ------------------------------------------------------
    # Merge depth datasets
    # ------------------------------------------------------

    df_0_5 = (
        depth_results[
            "0-5cm"
        ]
        .copy()
    )

    df_5_15 = (
        depth_results[
            "5-15cm"
        ]
        .copy()
    )

    # Rename columns
    df_0_5 = df_0_5.rename(
        columns={
            col: f"{col}_0_5"
            for col in df_0_5.columns
            if col != "adm1_name"
        }
    )

    df_5_15 = df_5_15.rename(
        columns={
            col: f"{col}_5_15"
            for col in df_5_15.columns
            if col != "adm1_name"
        }
    )

    merged = df_0_5.merge(
        df_5_15,
        on="adm1_name",
        how="outer"
    )

    # ------------------------------------------------------
    # Weighted 0-15 cm values
    # ------------------------------------------------------

    weight_0_5 = (
        DEPTHS["0-5cm"]
    )

    weight_5_15 = (
        DEPTHS["5-15cm"]
    )

    total_weight = (
        weight_0_5
        + weight_5_15
    )

    # ------------------------------------------------------
    # Mean
    # ------------------------------------------------------

    merged[
        "raw_mean"
    ] = (
        (
            merged[
                "mean_0_5"
            ]
            * weight_0_5
        )
        +
        (
            merged[
                "mean_5_15"
            ]
            * weight_5_15
        )
    ) / total_weight

    # ------------------------------------------------------
    # Median
    #
    # This is an approximation of the 0-15 cm median,
    # calculated from depth-specific county medians.
    # ------------------------------------------------------

    merged[
        "raw_median"
    ] = (
        (
            merged[
                "median_0_5"
            ]
            * weight_0_5
        )
        +
        (
            merged[
                "median_5_15"
            ]
            * weight_5_15
        )
    ) / total_weight

    # ------------------------------------------------------
    # Spatial standard deviation
    #
    # Approximate weighted depth variability.
    # ------------------------------------------------------

    merged[
        "raw_std"
    ] = (
        (
            merged[
                "std_0_5"
            ]
            * weight_0_5
        )
        +
        (
            merged[
                "std_5_15"
            ]
            * weight_5_15
        )
    ) / total_weight

    # ------------------------------------------------------
    # Overall min/max
    # ------------------------------------------------------

    merged[
        "raw_min"
    ] = merged[
        [
            "min_0_5",
            "min_5_15"
        ]
    ].min(
        axis=1
    )

    merged[
        "raw_max"
    ] = merged[
        [
            "max_0_5",
            "max_5_15"
        ]
    ].max(
        axis=1
    )

    # ------------------------------------------------------
    # Pixel support
    #
    # Use minimum of both depths so we know the spatial
    # support available in both layers.
    # ------------------------------------------------------

    merged[
        "pixel_count"
    ] = merged[
        [
            "pixel_count_0_5",
            "pixel_count_5_15"
        ]
    ].min(
        axis=1
    )

    # ------------------------------------------------------
    # Convert stored SoilGrids units
    # ------------------------------------------------------

    divisor = (
        config["divisor"]
    )

    for column in [
        "raw_mean",
        "raw_median",
        "raw_std",
        "raw_min",
        "raw_max"
    ]:

        merged[
            column
        ] = (
            merged[
                column
            ]
            / divisor
        )

    # ------------------------------------------------------
    # Standardized AgriIntel output
    # ------------------------------------------------------

    output = pd.DataFrame(
        {
            "country": COUNTRY,

            "iso3": ISO3,

            "adm1_name": (
                merged[
                    "adm1_name"
                ]
            ),

            "indicator": indicator,

            # Main value used by AgriIntel
            "value": (
                merged[
                    "raw_mean"
                ]
            ),

            "median": (
                merged[
                    "raw_median"
                ]
            ),

            "std": (
                merged[
                    "raw_std"
                ]
            ),

            "min": (
                merged[
                    "raw_min"
                ]
            ),

            "max": (
                merged[
                    "raw_max"
                ]
            ),

            "pixel_count": (
                merged[
                    "pixel_count"
                ]
            ),

            "depth": "0-15cm",

            "unit": (
                config[
                    "unit"
                ]
            ),

            "resolution": RESOLUTION,

            "source": SOURCE
        }
    )

    return output


# ==========================================================
# VALIDATE INDICATOR
# ==========================================================

def validate_indicator(
    df,
    indicator
):
    """
    Validate one soil indicator.
    """

    print(
        f"\n   Validation: {indicator}"
    )

    print(
        f"      Counties: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"      Missing: "
        f"{df['value'].isna().sum()}"
    )

    valid = (
        df["value"]
        .dropna()
    )

    if not valid.empty:

        print(
            f"      Range: "
            f"{valid.min():.3f} "
            f"to "
            f"{valid.max():.3f}"
        )

        print(
            f"      Mean: "
            f"{valid.mean():.3f}"
        )

        print(
            f"      Median: "
            f"{valid.median():.3f}"
        )


# ==========================================================
# VALIDATE FINAL DATASET
# ==========================================================

def validate_final_dataset(
    df
):
    """
    Final soil dataset validation.
    """

    print(
        "\n=========================================="
    )

    print(
        "SOIL DATASET VALIDATION"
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
        f"Indicators: "
        f"{df['indicator'].nunique()}"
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
                "indicator",
                "depth"
            ]
        )
        .sum()
    )

    print(
        f"Duplicate records: "
        f"{duplicates:,}"
    )

    expected_records = (
        EXPECTED_ADM1_UNITS
        * len(
            SOIL_PROPERTIES
        )
    )

    print(
        f"Expected records: "
        f"{expected_records:,}"
    )

    # ------------------------------------------------------
    # Indicator summary
    # ------------------------------------------------------

    print(
        "\nIndicator summary:"
    )

    summary = (
        df
        .groupby(
            "indicator"
        )["value"]
        .agg(
            [
                "count",
                "min",
                "mean",
                "median",
                "max"
            ]
        )
    )

    print(
        summary
    )

    # ------------------------------------------------------
    # Pixel coverage
    # ------------------------------------------------------

    print(
        "\nSpatial support:"
    )

    support = (
        df
        .groupby(
            "indicator"
        )["pixel_count"]
        .agg(
            [
                "min",
                "median",
                "max"
            ]
        )
    )

    print(
        support
    )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE PROCESSED DATA
# ==========================================================

def save_processed_data(
    df
):
    """
    Save county-level soil dataset.
    """

    csv_file = (
        PROCESSED_DIR
        / "kenya_soil_properties_adm1.csv"
    )

    excel_file = (
        PROCESSED_DIR
        / "kenya_soil_properties_adm1.xlsx"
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
        "\n💾 Processed soil data saved:"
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
# MAIN SOIL INGESTION PIPELINE
# ==========================================================

def ingest_soil():
    """
    Complete AgriIntel spatial SoilGrids pipeline.

    Workflow
    --------
    1. Load Kenya ADM1 boundaries
    2. Download SoilGrids spatial rasters
    3. Extract all valid pixels inside each county
    4. Calculate spatial statistics
    5. Combine 0-5 and 5-15 cm layers
    6. Convert units
    7. Validate
    8. Save
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL SOIL INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country:    {COUNTRY}"
    )

    print(
        f"Source:     {SOURCE}"
    )

    print(
        f"Resolution: {RESOLUTION}"
    )

    print(
        "Depth:      0-15 cm weighted topsoil"
    )

    print(
        "Method:     Spatial zonal aggregation"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # 1. Boundaries
    # ------------------------------------------------------

    boundaries = (
        load_boundaries()
    )

    # ------------------------------------------------------
    # 2. Download rasters
    # ------------------------------------------------------

    raster_files = (
        download_soil_layers()
    )

    results = []

    # ------------------------------------------------------
    # 3. Process properties
    # ------------------------------------------------------

    for (
        indicator,
        config
    ) in SOIL_PROPERTIES.items():

        property_df = (
            process_property(
                indicator=indicator,
                config=config,
                raster_files=raster_files,
                boundaries=boundaries
            )
        )

        validate_indicator(
            df=property_df,
            indicator=indicator
        )

        results.append(
            property_df
        )

    # ------------------------------------------------------
    # 4. Combine
    # ------------------------------------------------------

    soil = pd.concat(
        results,
        ignore_index=True
    )

    # ------------------------------------------------------
    # 5. Remove duplicates
    # ------------------------------------------------------

    soil = (
        soil
        .drop_duplicates(
            subset=[
                "iso3",
                "adm1_name",
                "indicator",
                "depth"
            ]
        )
        .copy()
    )

    # ------------------------------------------------------
    # 6. Sort
    # ------------------------------------------------------

    soil = (
        soil
        .sort_values(
            [
                "adm1_name",
                "indicator"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ------------------------------------------------------
    # 7. Final validation
    # ------------------------------------------------------

    validate_final_dataset(
        soil
    )

    # ------------------------------------------------------
    # 8. Save
    # ------------------------------------------------------

    save_processed_data(
        soil
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ SOIL INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return soil


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    soil = ingest_soil()

    print(
        soil.tail(20)
    )